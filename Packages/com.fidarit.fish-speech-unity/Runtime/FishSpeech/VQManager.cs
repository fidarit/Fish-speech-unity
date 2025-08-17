using System;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;
using DeviceType = Unity.InferenceEngine.DeviceType;

public class VQManager : IDisposable
{
    public const int SampleRate = 44_100;
    private const int NMels = 160;
    private const int FrameSize = Text2Semantic.CodebooksNum;

    private readonly Worker _encoderWorker;
    private readonly Worker _decoderWorker;

    private readonly LogMelSpectrogram _spectrogram = new(sampleRate: SampleRate, nMels: NMels);

    public VQManager(ModelAsset encoderModel, ModelAsset decoderModel, DeviceType device)
    {
        _encoderWorker = new Worker(ModelLoader.Load(encoderModel), device);
        _decoderWorker = new Worker(ModelLoader.Load(decoderModel), device);
    }

    public void Dispose()
    {
        _encoderWorker.Dispose();
        _decoderWorker.Dispose();
        _spectrogram.Dispose();
    }

    public async Awaitable<float[]> DecodeVqTokens(int[] codes, CancellationToken cancellationToken)
    {
        using var codesTensor = new Tensor<int>(new TensorShape(1, FrameSize, codes.Length / FrameSize), codes);

        _decoderWorker.SetInput("prompt", codesTensor);

        await _decoderWorker.ScheduleAsync(cancellationToken);

        return await _decoderWorker.GetOutputAsArray<float>("audio");
    }

    public async Awaitable<int[][]> EncodeReference(AudioClip audio, CancellationToken cancellationToken)
    {
        var audioData = new float[audio.samples];
        audio.GetData(audioData, 0);

        if (audio.channels > 1)
            audioData = ConvertToMono(audioData, audio.channels);

        var melData = _spectrogram.Compute(audioData);        
        using var melDataTensor = new Tensor<float>(new TensorShape(1, NMels, melData.Length / NMels), melData);

        _encoderWorker.SetInput("mels", melDataTensor);

        await _encoderWorker.ScheduleAsync(cancellationToken);

        return await _encoderWorker.GetOutputAs2DArray<int>("prompt");
    }

    private float[] ConvertToMono(float[] audio, int channels)
    {
        int samples = audio.Length / channels;
        float[] mono = new float[samples];
        for (int i = 0; i < samples; i++)
        {
            float sum = 0f;
            for (int c = 0; c < channels; c++)
            {
                sum += audio[i * channels + c];
            }
            mono[i] = sum / channels;
        }
        return mono;
    }
}