using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

public class Embeddings : IDisposable
{
    private readonly Worker _worker;

    public Embeddings(ModelAsset model, DeviceType device)
    {
        _worker = new Worker(ModelLoader.Load(model), device);
    }

    public void Dispose()
    {
        _worker.Dispose();
    }

    public async Task<Tensor<float>> Generate(int token)
    {
        using var inputTensor = new Tensor<int>(new TensorShape(1), new[] { token });

        _worker.SetInput("input", inputTensor);

        await _worker.ScheduleAsync();

        return await _worker.GetOutput<float>("output");
    }
}