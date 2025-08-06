using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;

public class VQManager : IDisposable
{
    public const int SampleRate = 44_100;

    private readonly BackendType _backend;

    private readonly Worker _encoderWorker;
    private readonly Worker _decoderWorker;

    private readonly LogMelSpectrogram _spectrogram = new(sampleRate: SampleRate);

    public VQManager(ModelAsset encoderModel, ModelAsset decoderModel, BackendType backend)
    {
        _encoderWorker = new Worker(ModelLoader.Load(encoderModel), _backend);
        _decoderWorker = new Worker(ModelLoader.Load(decoderModel), _backend);

        _backend = backend;
    }

    public void Dispose()
    {
        _encoderWorker.Dispose();
        _decoderWorker.Dispose();
        _spectrogram.Dispose();
    }

    public async Task<float[]> DecodeVqTokens(int[] codes)
    {
        var codesTensor = new Tensor<int>(new TensorShape(1, 8, codes.Length), codes);

        _decoderWorker.SetInput("promt", codesTensor);

        await _decoderWorker.ScheduleAsync();

        return await _decoderWorker.GetOutputAsArray<float>("audio");
    }

    public async Task<int[]> EncodeReference(AudioClip audio)
    {
        var audioData = new float[audio.samples];
        audio.GetData(audioData, 0);

        if (audio.channels > 1)
            audioData = ConvertToMono(audioData, audio.channels);

        var melData = _spectrogram.Compute(audioData, audio.frequency);        
        var melDataTensor = new Tensor<float>(new TensorShape(1, 1, melData.Length), melData);

        _encoderWorker.SetInput("mels", melDataTensor);

        await _encoderWorker.ScheduleAsync();

        return await _encoderWorker.GetOutputAsArray<int>("promt");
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