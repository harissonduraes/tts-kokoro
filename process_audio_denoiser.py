import soundfile as sf
import numpy as np
from pydub import AudioSegment
import os
import torch
import torchaudio
from demucs import api # Importa a API do Demucs

# Inicializa o modelo Demucs fora da função para evitar recarregar a cada chamada
print("Carregando modelo Demucs para separação de fontes (htdemucs)...")
# Verifica se CUDA está disponível para usar a GPU, caso contrário, usa CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Usaremos o modelo 'htdemucs', que é um modelo geral de separação de música.
# Ele separará em vocais, bateria, baixo e outros.
# Vamos considerar os 'vocais' como o nosso áudio limpo.
# O download do modelo ocorrerá na primeira vez que esta linha for executada.
demucs_separator = api.Separator(model="htdemucs", device=device)
print(f"Modelo Demucs carregado no dispositivo: {device}")


def process_audio_with_demucs(input_file, output_file):
    # 1. Carregar o áudio usando soundfile para processamento numérico
    data, samplerate = sf.read(input_file)

    # Se o áudio for estéreo, converta para mono para simplificar, a menos que queira processar estéreo
    # Demucs pode lidar com estéreo, mas para voz mono é comum e simplifica o pós-processamento.
    if data.ndim > 1:
        data = data.mean(axis=1)
    
    # Assegurar que os dados estejam no formato float32
    data = data.astype(np.float32)

    print(f"Áudio carregado: {input_file} (Sample Rate: {samplerate} Hz, Duração: {len(data)/samplerate:.2f}s)")

    # 2. Reamostragem para o sample rate do modelo Demucs (geralmente 44.1kHz para htdemucs)
    target_demucs_samplerate = demucs_separator.samplerate # Pega o sample rate que o modelo Demucs espera
    
    audio_tensor = torch.from_numpy(data).float().to(device)

    if samplerate != target_demucs_samplerate:
        print(f"Reamostrando áudio de {samplerate} Hz para {target_demucs_samplerate} Hz (Demucs)...")
        resampler_to_demucs = torchaudio.transforms.Resample(orig_freq=samplerate, new_freq=target_demucs_samplerate).to(device)
        audio_tensor = resampler_to_demucs(audio_tensor)
    
    # Adiciona uma dimensão de canal (mono = 1 canal) e uma dimensão de batch (1, 1, N)
    # Demucs espera tensores no formato (batch, channels, samples)
    audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0) # Transforma (samples,) em (1, 1, samples)

    # 3. Separar fontes com Demucs
    print("Separando fontes com Demucs (isso pode levar um tempo, especialmente na primeira execução)...")
    with torch.no_grad(): # Desativa o cálculo de gradientes para economizar memória e acelerar
        # demucs_separator.separate_tensor espera (batch, channels, samples)
        # Retorna um dicionário de tensores, cada um no formato (batch, channels, samples)
        stems = demucs_separator.separate_tensor(audio_tensor, rate=target_demucs_samplerate)

    # Pegar apenas a trilha de vocais
    # stems é um dicionário onde as chaves são 'vocals', 'drums', 'bass', 'other'
    # E os valores são tensores (batch, channels, samples)
    vocals_tensor = stems['vocals']
    
    # Remover as dimensões de batch e canal (se forem de tamanho 1), resultando em (samples,) para mono
    vocals_np = vocals_tensor.squeeze().cpu().numpy()

    # 4. Reamostragem de volta para o sample rate original
    if samplerate != target_demucs_samplerate:
        print(f"Reamostrando áudio de volta de {target_demucs_samplerate} Hz para {samplerate} Hz...")
        resampler_back = torchaudio.transforms.Resample(orig_freq=target_demucs_samplerate, new_freq=samplerate).to(device)
        vocals_np = resampler_back(torch.from_numpy(vocals_np).float().to(device)).cpu().numpy()

    # 5. Normalização de Volume (usando pydub)
    temp_demucs_vocals_file = "temp_demucs_vocals.wav"
    sf.write(temp_demucs_vocals_file, vocals_np, samplerate)

    if not os.path.exists(temp_demucs_vocals_file):
        print(f"Erro: Arquivo temporário '{temp_demucs_vocals_file}' não foi criado. Verifique permissões ou espaço em disco.")
        return

    try:
        audio_segment = AudioSegment.from_wav(temp_demucs_vocals_file)
    except Exception as e:
        print(f"Erro ao carregar arquivo temporário com pydub: {e}")
        print("Certifique-se de que o FFmpeg está instalado e no PATH do sistema.")
        os.remove(temp_demucs_vocals_file)
        return

    print("Normalizando volume...")
    normalized_audio_segment = audio_segment.normalize(headroom=-3.0)

    # 6. Salvar o áudio processado
    normalized_audio_segment.export(output_file, format="wav")
    print(f"Áudio processado salvo em: {output_file}")

    # Limpar o arquivo temporário
    os.remove(temp_demucs_vocals_file)
    print(f"Arquivo temporário '{temp_demucs_vocals_file}' removido.")


# Exemplo de uso:
input_wav = 'audio_completo.wav' # Seu arquivo gerado pelo Kokoro
output_wav = 'audio_melhorado_com_demucs.wav' # Novo nome para o arquivo de saída

# Certifique-se de que 'audio_completo.wav' existe antes de rodar este script
if not os.path.exists(input_wav):
    print(f"Erro: O arquivo de entrada '{input_wav}' não foi encontrado.")
else:
    process_audio_with_demucs(input_wav, output_wav)