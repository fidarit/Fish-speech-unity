using System;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;
using DeviceType = Unity.InferenceEngine.DeviceType;

public class Llama : IDisposable
{
    private readonly Tensor _temperature;
    private readonly Tensor _topP;
    private readonly Tensor _repetitionPenalty;

    private Tensor _k_caches;
    private Tensor _v_caches;

    private readonly Worker _worker;

    public Llama(ModelAsset modelAsset, DeviceType device,
        float temperature, float topP, float repetitionPenalty)
    {
        _worker = new Worker(ModelLoader.Load(modelAsset), device);

        _topP = new Tensor<float>(new TensorShape(), new[] { topP });
        _temperature = new Tensor<float>(new TensorShape(), new[] { temperature });
        _repetitionPenalty = new Tensor<float>(new TensorShape(), new[] { repetitionPenalty });

        var cacheShape = new TensorShape(24, 1, 2, 8192, 64);

        _k_caches = new Tensor<float>(cacheShape);
        _v_caches = new Tensor<float>(cacheShape);
    }

    public void Dispose()
    {
        _worker.Dispose();

        _topP.Dispose();
        _temperature.Dispose();
        _repetitionPenalty.Dispose();

        _k_caches.Dispose();
        _v_caches.Dispose();
    }

    public async Awaitable<Tensor<int>> Generate(
        Tensor<int> currentTokens,
        Tensor<int> inputPos,
        Tensor<int> prevTokens,
        CancellationToken cancellationToken)
    {
        _worker.SetInput("current_tokens", currentTokens);
        _worker.SetInput("input_pos", inputPos);
        _worker.SetInput("prev_tokens", prevTokens);

        _worker.SetInput("temperature", _temperature);
        _worker.SetInput("top_p", _topP);
        _worker.SetInput("repetition_penalty", _repetitionPenalty);

        _worker.SetInput("k_caches_in", _k_caches);
        _worker.SetInput("v_caches_in", _v_caches);

        await _worker.ScheduleAsync(cancellationToken);

        var tokens = await _worker.GetOutput<int>("token_logits");

        _worker.CopyOutput("k_caches_out", ref _k_caches);
        _worker.CopyOutput("v_caches_out", ref _v_caches);

        return tokens;
    }
}