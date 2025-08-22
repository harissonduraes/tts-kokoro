from kokoro import KPipeline
import soundfile as sf
import numpy as np

lang_code = "p"

pipeline = KPipeline(lang_code=lang_code, repo_id='hexgrad/Kokoro-82M')

text = '''
Tendo Jesus saído do templo, ia-se retirando, quando se aproximaram dele os seus discípulos para lhe mostrar as construções do templo. 
Ele, porém, lhes disse: Não vedes tudo isto? Em verdade vos digo que não ficará aqui pedra sobre pedra que não seja derribada.
'''

generator = pipeline(text, voice="pm_santa")

audio_chunks = []

for gs, ps, audio in generator:
    audio_chunks.append(audio)

audio_completo = np.concatenate(audio_chunks)
sf.write('audio_completo.wav', audio_completo, 24000)