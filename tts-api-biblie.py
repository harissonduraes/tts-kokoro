import requests
from kokoro import KPipeline
import soundfile as sf
import numpy as np

# 1. Definir a URL da API da Bíblia para o versículo desejado
# A URL fornecida já aponta para João 3:16 na tradução Almeida.
bible_api_url = "https://bible-api.com/João+3:16?translation=almeida"

# 2. Fazer a requisição HTTP para a API da Bíblia
try:
    response = requests.get(bible_api_url)
    response.raise_for_status()  # Levanta um erro para códigos de status HTTP ruins (4xx ou 5xx)
    data = response.json()

    # Extrair o texto do versículo da resposta JSON
    # A estrutura da resposta mostra que o texto está em data['text']
    bible_text = data.get('text', 'Texto não encontrado.')
    print(f"Texto obtido da Bíblia API: {bible_text}")

except requests.exceptions.RequestException as e:
    print(f"Erro ao conectar à API da Bíblia: {e}")
    bible_text = "Não foi possível obter o texto da Bíblia devido a um erro de conexão."
except KeyError:
    print("Erro: A estrutura da resposta da API não contém a chave 'text'.")
    bible_text = "Não foi possível obter o texto da Bíblia devido a uma estrutura de resposta inesperada."
except Exception as e:
    print(f"Ocorreu um erro inesperado: {e}")
    bible_text = "Ocorreu um erro inesperado ao processar a resposta da API."

# 3. Configurar e usar o pipeline TTS com o texto obtido
lang_code = "p" # 'p' para português, conforme seu código original

pipeline = KPipeline(lang_code=lang_code, repo_id='hexgrad/Kokoro-82M')

# Usar o texto obtido da API da Bíblia
text_to_synthesize = bible_text

# Verifica se o texto é válido antes de tentar sintetizar
if text_to_synthesize and text_to_synthesize != "Texto não encontrado." and "Não foi possível" not in text_to_synthesize:
    generator = pipeline(text_to_synthesize, voice="pm_santa")

    audio_chunks = []

    for gs, ps, audio in generator:
        audio_chunks.append(audio)

    audio_completo = np.concatenate(audio_chunks)
    sf.write('joao_3_16_audio.wav', audio_completo, 24000)
    print("Áudio de João 3:16 salvo como 'joao_3_16_audio.wav'")
else:
    print("Não foi possível gerar o áudio porque o texto da Bíblia não foi obtido com sucesso.")