using System;
using Unity.Collections;
using Unity.InferenceEngine;

public class LogMelSpectrogram : IDisposable
{
    private readonly int _nMels;
    private readonly int _nFreqs;

    private readonly LinearSpectrogram _spectrogram;
    private readonly Tensor _melFilterbank;
    private readonly Worker _melWorker;

    public int NMels => _nMels; // Expose nMels for shape calculation

    public LogMelSpectrogram(
        int sampleRate,
        int nFFT = 2048,
        int hopLength = 512,
        int nMels = 160)
    {
        this._nMels = nMels;
        this._nFreqs = nFFT / 2 + 1;

        var fMin = 0f;
        var fMax = sampleRate / 2f;

        _spectrogram = new(nFFT, hopLength);

        // Initialize mel filterbank
        _melFilterbank = MelScaleFBanks.CreateMelFilterbank(_nFreqs, nMels, fMin, fMax, sampleRate, true, true);
        _melWorker = BuildMelWorker(_nFreqs);
    }

    public void Dispose()
    {
        _spectrogram.Dispose();
        _melFilterbank.Dispose();
        _melWorker.Dispose();
    }

    public float[] Compute(float[] audio)
    {
        // Compute STFT
        using var stft = _spectrogram.ComputeSTFT(audio);

        // Apply mel filterbank
        var melSpec = ApplyMelScale(stft);

        return melSpec;
    }

    private Worker BuildMelWorker(int nFreqs)
    {
        var graph = new FunctionalGraph();
        var stftInput = graph.AddInput(DataType.Float, new DynamicTensorShape(nFreqs, -1));
        var melsInput = graph.AddInput(DataType.Float, _melFilterbank.shape);

        var uncompressed = Functional.MatMul(stftInput.Transpose(-1, -2), melsInput).Transpose(-1, -2);
        var compressed = Functional.Log(Functional.Clamp(uncompressed, 1e-5f, float.MaxValue));

        var model = graph.Compile(compressed);
        return new(model, BackendType.CPU);
    }


    private float[] ApplyMelScale(NativeArray<float> stft)
    {
        int nFrames = stft.Length / _nFreqs;

        using var input = new Tensor<float>(new(_nFreqs, nFrames), stft);
        _melWorker.Schedule(input, _melFilterbank);
        using var output = _melWorker.PeekOutput().ReadbackAndClone() as Tensor<float>;
        
        return output.DownloadToArray();
    }
}