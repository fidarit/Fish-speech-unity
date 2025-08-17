using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

public class LinearSpectrogram : IDisposable
{
    private readonly int _winLength;
    private readonly int _hopLength;
    private readonly int _nFreqs;

    private readonly NativeArray<float> _window;
    private readonly BurstSTFT _stft;

    public LinearSpectrogram(
        int nFFT = 2048,
        int hopLength = 512)
    {
        this._winLength = nFFT;
        this._hopLength = hopLength;
        this._nFreqs = nFFT / 2 + 1;

        // Initialize Hann window
        _window = new NativeArray<float>(_winLength, Allocator.Persistent);
        for (int i = 0; i < _winLength; i++)
        {
            _window[i] = 0.5f * (1f - math.cos(2f * math.PI * i / (_winLength - 1)));
        }

        _stft = new(nFFT);
    }

    public void Dispose()
    {
        if (_window.IsCreated) _window.Dispose();
        _stft.Dispose();
    }

    public NativeArray<float> ComputeSTFT(float[] audio)
    {
        using var signal = new NativeArray<float>(audio, Allocator.TempJob);

        // schedule and get handle
        var handle = _stft.ScheduleSTFT(
            y: signal,
            hopLength: _hopLength,
            winLength: _winLength,
            window: _window,
            center: true,
            onesided: true,
            output: out var complexSpec
        );

        int nFrames = complexSpec.Length / _nFreqs;

        // Создаем временный NativeArray для вычислений
        var result = new NativeArray<float>(nFrames * _nFreqs, Allocator.TempJob);

        // Запускаем параллельное вычисление спектрограммы
        new Pow2SqrtJob
        {
            input = complexSpec,
            output = result,
            nBins = _nFreqs
        }.Schedule(nFrames, 32, handle).Complete();

        // when done:
        complexSpec.Dispose();
        _stft.CleanupTempData();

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
                output[index] = math.sqrt(c.x * c.x + c.y * c.y + 1e-6f);
            }
        }
    }
}