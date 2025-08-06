using System.Threading.Tasks;
using Unity.InferenceEngine;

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

    public static async Task ScheduleAsync(this Worker worker)
    {
        var iterator = worker.ScheduleIterable();

        while (iterator.MoveNext())
            await Task.Yield();
    }
}