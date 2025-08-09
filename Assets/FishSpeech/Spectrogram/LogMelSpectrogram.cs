using System;
using System.IO;
using System.Linq;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

public class LogMelSpectrogram : IDisposable
{
    private readonly int nFFT;
    private readonly int winLength;
    private readonly int hopLength;
    private readonly int nMels;
    private readonly float fMin;
    private readonly float fMax;
    private readonly NativeArray<float> window;
    private readonly NativeArray<float> melFilterbank; // Flattened [nMels * nFreqs]
    private readonly BurstSTFT stft;

    public int NMels => nMels; // Expose nMels for shape calculation

    public LogMelSpectrogram(
        int sampleRate,
        int nFFT = 2048,
        int winLength = 2048,
        int hopLength = 512,
        int nMels = 160,
        float fMin = 0f,
        float? fMax = null)
    {
        this.nFFT = nFFT;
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
        melFilterbank = CreateMelFilterbank(nFFT / 2 + 1, nMels, fMin, this.fMax, sampleRate);

        stft = new(nFFT);
    }

    public float[] Compute(float[] audio)
    {
        // Compute STFT
        using var stft = ComputeSTFT(audio);

        Debug.LogWarning($"min1: {stft.Min()}");
        Debug.LogWarning($"max1: {stft.Max()}");

        // Apply mel filterbank
        using var melSpec = ApplyMelScale(stft);

        var result = melSpec.ToArray();

        Debug.LogWarning($"min2: {result.Min()}");
        Debug.LogWarning($"max2: {result.Max()}");


        SaveSpectrogramToPNG(result, "D:/spectrogram.png");

        return result;
    }

    public void Dispose()
    {
        if (window.IsCreated) window.Dispose();
        if (melFilterbank.IsCreated) melFilterbank.Dispose();
        stft.Dispose();
    }

    private NativeArray<float> ComputeSTFT(float[] audio)
    {
        using var signal = new NativeArray<float>(audio, Allocator.TempJob);

        // schedule and get handle
        var handle = stft.ScheduleSTFT(
            y: signal,
            hopLength: hopLength,
            winLength: winLength,
            window: window,
            center: true,
            onesided: true,
            output: out var complexSpec
        );

        int nBins = nFFT / 2 + 1;
        int nFrames = complexSpec.Length / nBins;

        // Создаем временный NativeArray для вычислений
        var result = new NativeArray<float>(nFrames * nBins, Allocator.TempJob);

        // Запускаем параллельное вычисление спектрограммы
        new Pow2SqrtJob
        {
            input = complexSpec,
            output = result,
            nBins = nBins
        }.Schedule(nFrames, 32, handle).Complete();

        // when done:
        complexSpec.Dispose();
        stft.CleanupTempData();

        return result;
    }

    [BurstCompile]
    private struct Pow2SqrtJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float2> input;
        [NativeDisableParallelForRestriction]
        [WriteOnly] public NativeArray<float> output;
        public int nBins;

        public void Execute(int frame)
        {
            for (int bin = 0; bin < nBins; bin++)
            {
                int index = frame * nBins + bin;
                float2 c = input[index];
                output[index] = math.sqrt(c.x * c.x + c.y * c.y);
            }
        }
    }

    private NativeArray<float> CreateMelFilterbank(int nFreqs, int nMels, float fMin, float fMax, int sampleRate)
    {
        float Mel(float hz) => 2595f * Mathf.Log10(1f + hz / 700f);
        float Hz(float mel) => 700f * (Mathf.Pow(10f, mel / 2595f) - 1f);
        float binFreq(float freq) => freq * (nFFT / 2f) / (sampleRate / 2f);

        float melMin = Mel(fMin);
        float melMax = Mel(fMax);

        // Центры фильтров в мел-пространстве
        var melPoints = new float[nMels + 2];
        for (int i = 0; i < melPoints.Length; i++)
            melPoints[i] = melMin + (melMax - melMin) * i / (nMels + 1);

        // Центры фильтров в частотах (Hz)
        var hzPoints = new float[nMels + 2];
        for (int i = 0; i < hzPoints.Length; i++)
            hzPoints[i] = Hz(melPoints[i]);

        // Индексы частотных бинов (float) и целочисленные с ограничением
        var binPoints = new float[nMels + 2];
        for (int i = 0; i < binPoints.Length; i++)
            binPoints[i] = binFreq(hzPoints[i]);

        var fb = new NativeArray<float>(nMels * nFreqs, Allocator.Persistent);

        // Построим треугольные фильтры
        for (int m = 0; m < nMels; m++)
        {
            int left = (int)math.floor(binPoints[m]);
            int center = (int)math.floor(binPoints[m + 1]);
            int right = (int)math.floor(binPoints[m + 2]);

            for (int k = 0; k < nFreqs; k++)
            {
                float weight = 0f;
                if (k >= left && k <= center)
                    weight = (k - binPoints[m]) / (binPoints[m + 1] - binPoints[m]);
                else if (k >= center && k <= right)
                    weight = (binPoints[m + 2] - k) / (binPoints[m + 2] - binPoints[m + 1]);

                // clamp weight >=0
                if (weight < 0f) weight = 0f;

                fb[m * nFreqs + k] = weight;
            }
        }

        // Нормировка по Slaney (L1 нормировка по freq)
        for (int m = 0; m < nMels; m++)
        {
            float norm = 0f;
            for (int k = 0; k < nFreqs; k++)
                norm += fb[m * nFreqs + k];

            if (norm > 0f)
                for (int k = 0; k < nFreqs; k++)
                    fb[m * nFreqs + k] /= norm;
        }

        return fb;
    }

    private NativeArray<float> ApplyMelScale(NativeArray<float> stft)
    {
        int nFreqs = nFFT / 2 + 1;
        int nFrames = stft.Length / nFreqs;

        var melOutput = new NativeArray<float>(nFrames * nMels, Allocator.TempJob);
        var job = new MelScaleJob
        {
            Stft = stft,
            Filterbank = melFilterbank,
            Output = melOutput,
            NFrames = nFrames,
            NFreqs = nFreqs,
            NMels = nMels
        };

        var handle = job.Schedule(nFrames, 64);
        handle.Complete();

        return melOutput;
    }

    [BurstCompile]
    private struct MelScaleJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> Stft;          // frames x nFreq
        [ReadOnly] public NativeArray<float> Filterbank;    // nMel x nFreq

        [NativeDisableParallelForRestriction]
        [WriteOnly] public NativeArray<float> Output;       // frames x nMel

        public int NFrames;
        public int NFreqs;
        public int NMels;

        public void Execute(int frameIdx)
        {
            int frameOffset = frameIdx * NFreqs;
            int melOffset = frameIdx * NMels;

            for (int m = 0; m < NMels; m++)
            {
                float sum = 0f;
                int melFbOffset = m * NFreqs;
                for (int k = 0; k < NFreqs; k++)
                {
                    sum += Stft[frameOffset + k] * Filterbank[melFbOffset + k];
                }

                Output[melOffset + m] = math.log(math.max(sum, 1e-5f));
            }
        }
    }


    private void SaveSpectrogramToPNG(float[] spectrogram, string filePath)
    {
        int nFreqs = NMels;
        int nFrames = spectrogram.Length / nFreqs;

        // Create texture
        var texture = new Texture2D(nFrames, nFreqs, TextureFormat.RGBA32, false);

        var max = spectrogram.Max();
        var min = spectrogram.Min();

        // Заполняем текстуру (транспонируя данные)
        for (int y = 0; y < nFreqs; y++)  
        {
            for (int x = 0; x < nFrames; x++)  
            {
                int srcIndex = x * nFreqs + (nFreqs - 1 - y);
                float value = spectrogram[srcIndex];

                byte normalized = (byte)(255 * Mathf.InverseLerp(min, max, value));

                texture.SetPixel(x, y, new Color32(normalized, normalized, normalized, 255));
            }
        }

        texture.Apply();

        // Encode texture to PNG
        byte[] pngData = ImageConversion.EncodeToPNG(texture);

        // Save to file
        File.WriteAllBytes(filePath, pngData);

        // Clean up
        UnityEngine.Object.Destroy(texture);
    }
}