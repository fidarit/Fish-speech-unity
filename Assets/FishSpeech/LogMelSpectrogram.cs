using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using UnityEngine;
using static TMPro.SpriteAssetUtilities.TexturePacker_JsonArray;

public class LogMelSpectrogram : IDisposable
{
    private readonly int sampleRate;
    private readonly int nFft;
    private readonly int winLength;
    private readonly int hopLength;
    private readonly int nMels;
    private readonly float fMin;
    private readonly float fMax;
    private readonly NativeArray<float> window;
    private readonly NativeArray<float> melFilterbank; // Flattened [nMels * nFreqs]
    private readonly BurstFFT fft;

    public int NMels => nMels; // Expose nMels for shape calculation

    public LogMelSpectrogram(
        int sampleRate = 44100,
        int nFft = 2048,
        int winLength = 2048,
        int hopLength = 512,
        int nMels = 160,
        float fMin = 0f,
        float? fMax = null)
    {
        this.sampleRate = sampleRate;
        this.nFft = nFft;
        this.winLength = winLength;
        this.hopLength = hopLength;
        this.nMels = nMels;
        this.fMin = fMin;
        this.fMax = fMax ?? sampleRate / 2f;

        // Initialize Hann window
        window = new NativeArray<float>(winLength, Allocator.Persistent);
        for (int i = 0; i < winLength; i++)
        {
            window[i] = 0.5f * (1f - Mathf.Cos(2f * Mathf.PI * i / (winLength - 1)));
        }

        // Initialize mel filterbank
        melFilterbank = CreateMelFilterbank(nFft / 2 + 1, nMels, fMin, this.fMax, sampleRate);

        // Initialize BurstFft
        fft = new BurstFFT(nFft);
    }

    public float[] Compute(float[] audio, int inputSampleRate = 0)
    {
        // Resample if necessary
        if (inputSampleRate != 0 && inputSampleRate != sampleRate)
        {
            audio = Resample(audio, inputSampleRate, sampleRate);
        }

        // Compute STFT
        float[,] stft = ComputeSTFT(audio);

        // Apply mel filterbank
        float[,] melSpec = ApplyMelScale(stft);

        // Log compression
        float[] result = Compress(melSpec);

        return result;
    }

    public void Dispose()
    {
        if (window.IsCreated) window.Dispose();
        if (melFilterbank.IsCreated) melFilterbank.Dispose();
        fft.Dispose();
    }

    private float[] Resample(float[] audio, int origFreq, int newFreq)
    {
        int newLength = (int)((long)audio.Length * newFreq / origFreq);
        float[] resampled = new float[newLength];

        using (var input = new NativeArray<float>(audio, Allocator.TempJob))
        using (var output = new NativeArray<float>(newLength, Allocator.TempJob))
        {
            var job = new ResampleJob
            {
                Input = input,
                Output = output,
                Scale = (float)origFreq / newFreq,
                InputLength = audio.Length
            };

            JobHandle handle = job.Schedule(newLength, 64);
            handle.Complete();
            output.CopyTo(resampled);
        }
        return resampled;
    }

    [BurstCompile]
    private struct ResampleJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> Input;
        public NativeArray<float> Output;
        public float Scale;
        public int InputLength;

        public void Execute(int index)
        {
            float pos = index * Scale;
            int idx = (int)pos;
            float frac = pos - idx;

            if (idx + 1 < InputLength)
            {
                Output[index] = Input[idx] * (1f - frac) + Input[idx + 1] * frac;
            }
            else
            {
                Output[index] = Input[idx];
            }
        }
    }

    private float[,] ComputeSTFT(float[] audio)
    {
        int nFrames = 1 + (audio.Length - winLength) / hopLength;
        int nFreqs = nFft / 2 + 1;
        float[,] stft = new float[nFrames, nFreqs];

        using (var input = new NativeArray<float>(audio, Allocator.TempJob))
        using (var frameData = new NativeArray<float>(nFft, Allocator.TempJob))
        using (var stftOutput = new NativeArray<float>(nFrames * nFreqs, Allocator.TempJob))
        {
            var job = new STFTJob
            {
                Input = input,
                Window = window,
                Output = stftOutput,
                NFrames = nFrames,
                NFreqs = nFreqs,
                WinLength = winLength,
                HopLength = hopLength,
                InputLength = audio.Length,
                FftInput = frameData
            };

            var frame = 64;
            JobHandle handle = job.Schedule(nFrames, frame);
            handle.Complete();


            // Compute FFT using BurstFft
            fft.Transform(job.FftInput);

            // Copy spectrum to output (adjust for epsilon)
            for (int i = 0; i < job.NFreqs; i++)
            {
                job.Output[frame * job.NFreqs + i] = Mathf.Sqrt(fft.Spectrum[i] * fft.Spectrum[i] + 1e-6f);
            }

            // Copy to managed array
            for (int i = 0; i < nFrames; i++)
            {
                for (int j = 0; j < nFreqs; j++)
                {
                    stft[i, j] = stftOutput[i * nFreqs + j];
                }
            }
        }

        return stft;
    }

    [BurstCompile]
    private struct STFTJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> Input;
        [ReadOnly] public NativeArray<float> Window;
        public NativeArray<float> Output;
        public NativeArray<float> FftInput;
        public int NFrames;
        public int NFreqs;
        public int WinLength;
        public int HopLength;
        public int InputLength;

        public void Execute(int frame)
        {
            int start = frame * HopLength;
            int padLeft = (WinLength - HopLength) / 2;
            int padRight = (WinLength - HopLength + 1) / 2;

            // Apply padding (reflect mode)
            for (int i = 0; i < WinLength; i++)
            {
                int idx = start + i - padLeft;
                if (idx < 0)
                    idx = -idx;
                else if (idx >= InputLength)
                    idx = 2 * InputLength - idx - 2;
                float value = idx >= 0 && idx < InputLength ? Input[idx] : 0f;
                FftInput[i] = value * Window[i];
            }
            for (int i = WinLength; i < FftInput.Length; i++)
            {
                FftInput[i] = 0f;
            }
        }
    }

    private NativeArray<float> CreateMelFilterbank(int nFreqs, int nMels, float fMin, float fMax, int sampleRate)
    {
        float Mel(float hz) => 2595f * Mathf.Log10(1f + hz / 700f);
        float Hz(float mel) => 700f * (Mathf.Pow(10f, mel / 2595f) - 1f);

        float melMin = Mel(fMin);
        float melMax = Mel(fMax);
        float[] melPoints = new float[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            melPoints[i] = melMin + i * (melMax - melMin) / (nMels + 1);
            melPoints[i] = Hz(melPoints[i]);
        }

        int[] bins = new int[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            bins[i] = Mathf.FloorToInt((nFreqs - 1) * melPoints[i] / (sampleRate / 2f));
        }

        NativeArray<float> fb = new NativeArray<float>(nMels * nFreqs, Allocator.Persistent);
        for (int m = 1; m <= nMels; m++)
        {
            for (int k = bins[m - 1]; k < bins[m]; k++)
            {
                fb[(m - 1) * nFreqs + k] = (k - bins[m - 1]) / (float)(bins[m] - bins[m - 1]);
            }
            for (int k = bins[m]; k < bins[m + 1]; k++)
            {
                fb[(m - 1) * nFreqs + k] = (bins[m + 1] - k) / (float)(bins[m + 1] - bins[m]);
            }
        }

        // Normalize (Slaney norm)
        for (int m = 0; m < nMels; m++)
        {
            float norm = 2f / (melPoints[m + 2] - melPoints[m]);
            for (int k = 0; k < nFreqs; k++)
            {
                fb[m * nFreqs + k] *= norm;
            }
        }

        return fb;
    }

    private float[,] ApplyMelScale(float[,] stft)
    {
        int nFrames = stft.GetLength(0);
        int nFreqs = stft.GetLength(1);
        float[,] melSpec = new float[nFrames, nMels];

        // Create and populate temporary NativeArray before using block
        NativeArray<float> stftInput = new NativeArray<float>(nFrames * nFreqs, Allocator.TempJob);
        for (int i = 0; i < nFrames; i++)
        {
            for (int j = 0; j < nFreqs; j++)
            {
                stftInput[i * nFreqs + j] = stft[i, j];
            }
        }

        using (stftInput)
        using (var melOutput = new NativeArray<float>(nFrames * nMels, Allocator.TempJob))
        {
            var job = new MelScaleJob
            {
                Stft = stftInput,
                Filterbank = melFilterbank,
                Output = melOutput,
                NFrames = nFrames,
                NFreqs = nFreqs,
                NMels = nMels
            };

            JobHandle handle = job.Schedule(nFrames, 64);
            handle.Complete();

            // Copy to managed array
            for (int i = 0; i < nFrames; i++)
            {
                for (int j = 0; j < nMels; j++)
                {
                    melSpec[i, j] = melOutput[i * nMels + j];
                }
            }
        }

        return melSpec;
    }

    [BurstCompile]
    private struct MelScaleJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> Stft;
        [ReadOnly] public NativeArray<float> Filterbank;
        public NativeArray<float> Output;
        public int NFrames;
        public int NFreqs;
        public int NMels;

        public void Execute(int frame)
        {
            for (int m = 0; m < NMels; m++)
            {
                float sum = 0f;
                for (int k = 0; k < NFreqs; k++)
                {
                    sum += Stft[frame * NFreqs + k] * Filterbank[m * NFreqs + k];
                }
                Output[frame * NMels + m] = sum;
            }
        }
    }

    private float[] Compress(float[,] melSpec)
    {
        int nFrames = melSpec.GetLength(0);
        int nMels = melSpec.GetLength(1);
        float[] result = new float[nFrames * nMels];

        // Create and populate temporary NativeArray before using block
        NativeArray<float> input = new NativeArray<float>(nFrames * nMels, Allocator.TempJob);
        for (int i = 0; i < nFrames; i++)
        {
            for (int j = 0; j < nMels; j++)
            {
                input[i * nMels + j] = melSpec[i, j];
            }
        }

        using (input)
        using (var output = new NativeArray<float>(nFrames * nMels, Allocator.TempJob))
        {
            var job = new CompressJob
            {
                Input = input,
                Output = output
            };

            JobHandle handle = job.Schedule(nFrames * nMels, 64);
            handle.Complete();

            output.CopyTo(result);
        }

        return result;
    }

    [BurstCompile]
    private struct CompressJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> Input;
        public NativeArray<float> Output;

        public void Execute(int index)
        {
            Output[index] = Mathf.Log(Mathf.Max(Input[index], 1e-5f));
        }
    }
}