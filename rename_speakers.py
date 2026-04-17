import json

SPEAKER_NAMES = {
    'Speaker 1':  'Ricardo (TV Peru)',
    'Speaker 2':  'Jose Luna Galvez (Podemos Peru)',
    'Speaker 3':  'Periodista (TV Peru)',
    'Speaker 4':  'Fernando (Conductor JNE)',
    'Speaker 5':  'Claudia Quiroga (Conductora JNE)',
    'Speaker 6':  'Narrador',
    'Speaker 7':  'Marisol Perez Tello (Primero la Gente)',
    'Speaker 8':  'Pablo Alfonso Lopez Chao (Ahora Nacion)',
    'Speaker 9':  'Johnny Lescano (Cooperacion Popular)',
    'Speaker 10': 'Carlos Alvarez Loaiza (Pais para Todos)',
    'Speaker 11': 'Fernando Oliveira Vega (Frente de la Esperanza)',
    'Speaker 12': 'Wolfgang Grosso (Integridad Democratica)',
    'Speaker 13': 'Cesar Acuna Peralta (Alianza para el Progreso)',
    'Speaker 14': 'Jose Williams Zapata (Avanza Pais)',
    'Speaker 15': 'Rafael Lopez Aliaga (Renovacion Popular)',
    'Speaker 16': 'Alex Gonzalez Castillo (Partido Democrata Verde)',
}

src = r'c:/Users/Asd/Downloads/tmpo9pic9qq_transcript (1).json'
dst_json = r'c:/Users/Asd/Downloads/debate_presidencial_2026_identificado.json'
dst_txt  = r'c:/Users/Asd/Downloads/debate_presidencial_2026.txt'

with open(src, encoding='utf-8') as f:
    data = json.load(f)

for seg in data['segments']:
    seg['speaker'] = SPEAKER_NAMES.get(seg['speaker'], seg['speaker'])

data['metadata']['speaker_names_resolved'] = True

with open(dst_json, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

lines = ['DEBATE PRESIDENCIAL PERU 2026', '=' * 70, '']
for seg in data['segments']:
    lines.append(f'[{seg["speaker"]}  {seg["start"]} - {seg["end"]}]')
    lines.append(seg['text'])
    lines.append('')

with open(dst_txt, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))

print(f'JSON: {dst_json}')
print(f'TXT:  {dst_txt}')
print(f'Total segmentos: {len(data["segments"])}')
