using System;
using Unity.InferenceEngine;

public class Embeddings : IDisposable
{
    private readonly Worker _worker;
    private readonly Tensor<int> _input;

    public Embeddings(ModelAsset model, DeviceType device)
    {
        _worker = new Worker(ModelLoader.Load(model), device);
        _input = new Tensor<int>(new TensorShape(1));

        _worker.SetInput("input", _input);
    }

    public void Dispose()
    {
        _worker.Dispose();
        _input.Dispose();
    }

    public Tensor<float> Generate(int token)
    {
        _input[0] = token;
        _worker.Schedule();

        return (Tensor<float>)_worker.PeekOutput();
    }
}