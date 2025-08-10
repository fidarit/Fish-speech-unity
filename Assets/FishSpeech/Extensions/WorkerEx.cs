using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;

public static class WorkerEx
{
    public static async Task<Tensor<T>> GetOutput<T>(this Worker worker, string name) where T : unmanaged
    {
        using var output = worker.PeekOutput(name) as Tensor<T>;

        return await output.ReadbackAndCloneAsync();
    }
    
    public static async Task<T[]> GetOutputAsArray<T>(this Worker worker, string name) where T : unmanaged
    {
        using var clonedOutput = await worker.GetOutput<T>(name);

        return clonedOutput.DownloadToArray();
    }
    
    public static async Task<T[][]> GetOutputAs2DArray<T>(this Worker worker, string name) where T : unmanaged
    {
        using var clonedOutput = await worker.GetOutput<T>(name);

        var shape = clonedOutput.shape;
        while (shape.rank > 2 && shape[0] == 1)
            shape = shape.Squeeze(0);

        if (shape.rank == 1)
            shape = shape.Unsqueeze(0);

        clonedOutput.Reshape(shape);

        var dim0 = shape[0];
        var dim1 = shape[1];
        var result = new T[dim0][];
        for (int i = 0; i < dim0; i++)
        {
            result[i] = new T[dim1];
            for (int j = 0; j < dim1; j++)
                result[i][j] = clonedOutput[i, j];
        }

        return result;
    }

    public static async Task ScheduleAsync(this Worker worker, float desiredFrameRate = 60f)
    {
#if UNITY_EDITOR
        worker.Schedule();
#else
        var iterator = worker.ScheduleIterable();

        var lastUpdateTime = Time.unscaledTime;
        var maxDeltaTime = 1f / desiredFrameRate;
        while (iterator.MoveNext())
        {
            if (Time.unscaledTime - lastUpdateTime < maxDeltaTime)
                continue;
            
            await Task.Yield();
            lastUpdateTime = Time.unscaledTime;
        }
#endif
    }
}