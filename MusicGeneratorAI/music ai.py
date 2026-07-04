from music21 import converter, instrument, note, chord
import os

# Change this if using a smaller dataset later
dataset_path = "dataset/sample"

notes = []

files = [f for f in os.listdir(dataset_path) if f.endswith(".mid") or f.endswith(".midi")]

print(f"Found {len(files)} MIDI files\n")

for i, file in enumerate(files):

    print(f"\n[{i+1}/{len(files)}] Reading: {file}")

    try:
        midi = converter.parse(os.path.join(dataset_path, file))

        parts = instrument.partitionByInstrument(midi)

        if parts:
            notes_to_parse = parts.parts[0].recurse()
        else:
            notes_to_parse = midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

        print("✓ Done")

    except Exception as e:
        print("❌ Error:", e)

print("\nFinished!")
print("Total Notes:", len(notes))

# ---------------------------------------
# Convert notes into numbers
# ---------------------------------------

print("\nPreparing training data...")

# Get all unique notes
pitchnames = sorted(set(notes))

# Create dictionary
note_to_num = {}

for number, note_name in enumerate(pitchnames):
    note_to_num[note_name] = number

print("Unique Notes:", len(pitchnames))

# Create sequences
sequence_length = 50

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):

    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append([note_to_num[n] for n in sequence_in])
    network_output.append(note_to_num[sequence_out])

print("Training Sequences:", len(network_input))

# ---------------------------------------
# Build LSTM Model
# ---------------------------------------

import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.utils import to_categorical

print("\nBuilding AI model...")

# Convert input to NumPy array
network_input = np.reshape(network_input, (len(network_input), sequence_length, 1))

# Normalize values
network_input = network_input / float(len(pitchnames))

# Convert output into categorical format
network_output = to_categorical(network_output)

# Create model
model = Sequential()

model.add(LSTM(
    256,
    input_shape=(network_input.shape[1], network_input.shape[2]),
    return_sequences=True
))

model.add(Dropout(0.3))

model.add(LSTM(256))

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.3))

model.add(Dense(len(pitchnames), activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

print("AI Model Built Successfully!")

# ---------------------------------------
# Train the AI
# ---------------------------------------

print("\nTraining AI...")

history = model.fit(
    network_input,
    network_output,
    epochs=5,
    batch_size=64
)

print("\nTraining Completed!")

# Save the trained model
model.save("music_model.keras")

print("Model saved as music_model.keras")