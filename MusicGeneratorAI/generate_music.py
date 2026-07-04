import random
import numpy as np
import os

from music21 import instrument, note, chord, stream, converter
from tensorflow.keras.models import load_model

print("Loading AI Model...")
model = load_model("music_model.keras")
print("Model Loaded Successfully!")

dataset_path = "dataset/sample"

notes = []

# Read MIDI files
for file in os.listdir(dataset_path):

    if file.endswith(".mid") or file.endswith(".midi"):

        midi = converter.parse(os.path.join(dataset_path, file))

        parts = instrument.partitionByInstrument(midi)

        if parts:
            notes_to_parse = parts.parts[0].recurse()
        else:
            notes_to_parse = midi.flatten().notes

        for element in notes_to_parse:

            if isinstance(element, note.Note):
                notes.append(str(element.pitch))

            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

pitchnames = sorted(set(notes))

note_to_num = {n: i for i, n in enumerate(pitchnames)}
num_to_note = {i: n for i, n in enumerate(pitchnames)}

sequence_length = 50

network_input = []

for i in range(len(notes) - sequence_length):
    sequence = notes[i:i + sequence_length]
    network_input.append([note_to_num[n] for n in sequence])

start = random.randint(0, len(network_input) - 1)

pattern = network_input[start]

prediction_output = []

print("\nGenerating Music...\n")

for _ in range(200):

    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(prediction_input, verbose=0)

    index = np.argmax(prediction)

    result = num_to_note[index]

    prediction_output.append(result)

    pattern.append(index)
    pattern = pattern[1:]

print("Music Generated Successfully!")

offset = 0
output_notes = []

for pattern in prediction_output:

    if '.' in pattern or pattern.isdigit():

        notes_in_chord = pattern.split('.')

        chord_notes = []

        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            chord_notes.append(new_note)

        new_chord = chord.Chord(chord_notes)
        new_chord.offset = offset
        output_notes.append(new_chord)

    else:

        new_note = note.Note(pattern)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.5

generated_stream = stream.Stream(output_notes)

os.makedirs("output", exist_ok=True)

output_file = "output/generated.mid"

generated_stream.write("midi", fp=output_file)

print("\nGenerated music saved as:")
print(output_file)