import soundfile as sf
import numpy as np
from pydub import AudioSegment
# from pydub.silence import split_on_silence # Removido porque não está sendo usado
import noisereduce as nr
import os # Importar para lidar com arquivos temporários

def process_audio(input_file, output_file):
    # 1. Carregar o áudio usando soundfile para processamento numérico
    data, samplerate = sf.read(input_file)

    # Se o áudio for estéreo, converta para mono para a maioria dos algoritmos de redução de ruído
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Assegurar que os dados estejam no formato float32, que é comum para processamento
    data = data.astype(np.float32)

    print(f"Áudio carregado: {input_file} (Sample Rate: {samplerate} Hz, Duração: {len(data)/samplerate:.2f}s)")

    # 2. Redução de Ruído (usando noisereduce)
    print("Aplicando redução de ruído...")
    # Removido o argumento 'verbose' que causava o TypeError
    reduced_noise_audio = nr.reduce_noise(y=data, sr=samplerate, prop_decrease=0.9)
    # prop_decrease: 0.0 (sem redução) a 1.0 (redução máxima). Ajuste conforme necessário.

    # 3. Normalização de Volume (usando pydub)
    temp_reduced_file = "temp_reduced_noise.wav"
    sf.write(temp_reduced_file, reduced_noise_audio, samplerate)

    # Verifica se o arquivo temporário foi criado antes de tentar carregar
    if not os.path.exists(temp_reduced_file):
        print(f"Erro: Arquivo temporário '{temp_reduced_file}' não foi criado. Verifique permissões ou espaço em disco.")
        return

    try:
        audio_segment = AudioSegment.from_wav(temp_reduced_file)
    except Exception as e:
        print(f"Erro ao carregar arquivo temporário com pydub: {e}")
        print("Certifique-se de que o FFmpeg está instalado e no PATH do sistema.")
        os.remove(temp_reduced_file) # Tenta limpar o arquivo temporário
        return

    # Normalizar o pico de volume para -3 dBFS (decibéis em relação à escala completa)
    print("Normalizando volume...")
    normalized_audio_segment = audio_segment.normalize(headroom=-3.0)

    # 4. Salvar o áudio processado
    normalized_audio_segment.export(output_file, format="wav")
    print(f"Áudio processado salvo em: {output_file}")

    # Limpar o arquivo temporário
    os.remove(temp_reduced_file)
    print(f"Arquivo temporário '{temp_reduced_file}' removido.")


# Exemplo de uso:
input_wav = 'audio_completo.wav' # Seu arquivo gerado pelo Kokoro
output_wav = 'audio_melhorado.wav'

# Certifique-se de que 'audio_completo.wav' existe antes de rodar este script
if not os.path.exists(input_wav):
    print(f"Erro: O arquivo de entrada '{input_wav}' não foi encontrado.")
else:
    process_audio(input_wav, output_wav)