# Speech Signal Processing

A Python-based speech signal analysis project completed as part of CSC3160 (Assignment 1). It compares a reference utterance with a personal recording using acoustic features and temporal alignment.

## Methods

- MFCC extraction with 20, 30 and 40 ms analysis windows and a 10 ms hop at 16 kHz.
- Audio resampling to 16 kHz and export as 24-bit PCM WAV.
- Fundamental frequency estimation using YIN (50–500 Hz).
- Mel-spectrogram alignment using FastDTW and Euclidean distance.
- Timestamp transfer for a target word using the DTW alignment path.

## Example results

The original experiment mapped the reference interval for “Commission” (3.100–3.400 s) to an estimated interval of **3.225–3.512 s** in the personal recording. This is an alignment-based estimate, not a general-purpose speech recognizer.

### Aligned Mel-spectrograms

![Aligned reference](figures/aligned_reference.png)
![Aligned recording](figures/aligned_myvoice.png)

### Pitch trajectories

![Reference pitch](figures/pitch_reference.png)
![Recording pitch](figures/pitch_myvoice.png)

### MFCC comparison

[20 ms](figures/mfcc20.png) | [30 ms](figures/mfcc30.png) | [40 ms](figures/mfcc40.png)

## Installation and usage

Python 3.12 was recorded in the original notebook metadata. Create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place `reference.wav` and `my_voice.wav` in the repository root. These input recordings are not distributed here; use your own authorized recordings of the same sentence. The script creates `my_voice_16k.wav` and output plots in the working directory. The example target-word timestamps are specific to the original reference audio; update them if using another reference.

```bash
python Assignment1.py
```

Alternatively, run `jupyter notebook assignment.ipynb` and execute the cells in order. The notebook retains the original experiment outputs as examples. Fresh results depend on the input audio and dependency versions.

## Project files

- `Assignment1.py`: standalone analysis script.
- `assignment.ipynb`: interactive notebook.
- `figures/`: saved visualizations from the original experiment.
- `requirements.txt`: Python dependencies.

## Academic context

This is coursework, not a production speech recognition system. The original audio and university report are not included for privacy and redistribution reasons.
