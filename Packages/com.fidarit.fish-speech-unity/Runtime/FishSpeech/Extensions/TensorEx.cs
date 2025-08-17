using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

public static class TensorEx
{
    private static Tensor<T> GetSingleOutput<T>(Worker worker, Tensor<T> input, bool lessAllocation) where T : unmanaged
    {
        if (lessAllocation)
        {
            Tensor result = input;
            worker.CopyOutput(0, ref result);

            return input;
        }
        else
            return worker.PeekOutput().ReadbackAndClone() as Tensor<T>;
    }

    public static Tensor<T> Transform<T>(this Tensor<T> tensor, Func<FunctionalTensor, FunctionalTensor> func, bool lessAllocation = false) where T : unmanaged
    {
        if (tensor == null)
            return null;

        var graph = new FunctionalGraph();
        var arg1 = graph.AddInput<T>(tensor.shape);

        var model = graph.Compile(func(arg1));
        using var worker = new Worker(model, BackendType.CPU);
        worker.Schedule(tensor);

        return GetSingleOutput(worker, tensor, lessAllocation);
    }

    public static Tensor<T> Transform<T>(this Tensor<T> tensor, Tensor<T> arg, Func<FunctionalTensor, FunctionalTensor, FunctionalTensor> func, bool lessAllocation = false) where T : unmanaged
    {
        if (tensor == null)
            return null;

        var graph = new FunctionalGraph();
        var arg1 = graph.AddInput<T>(tensor.shape);
        var arg2 = graph.AddInput<T>(arg.shape);

        var model = graph.Compile(func(arg1, arg2));
        using var worker = new Worker(model, BackendType.CPU);
        worker.Schedule(tensor, arg);

        return GetSingleOutput(worker, tensor, lessAllocation);
    }


    public static Tensor<T> Slice<T>(this Tensor<T> tensor, params Range[] ranges) where T : unmanaged => tensor.Transform(t => t[ranges]);
    public static Tensor<T> Slice<T>(this Tensor<T> tensor, Index index1, Range range2) where T : unmanaged => tensor.Transform(t => t[index1, range2]);


    public static Tensor<T> View<T>(this Tensor<T> tensor, params int[] indices) where T : unmanaged
    {
        tensor = tensor.ReadbackAndClone();
        tensor.View_(indices);

        return tensor;
    }

    public static void View_<T>(this Tensor<T> tensor, params int[] indices) where T : unmanaged
    {
        var totalElements = tensor.shape.length;

        // Count and find index of -1
        int minusOneCount = indices.Count(x => x == -1);
        if (minusOneCount > 1)
            throw new ArgumentException("Only one dimension can be specified as -1.");

        if (minusOneCount == 1)
        {
            // Calculate product of known dimensions
            long knownProduct = 1;
            int minusOneIndex = -1;
            for (int i = 0; i < indices.Length; i++)
            {
                if (indices[i] == -1)
                    minusOneIndex = i;

                else if (indices[i] <= 0)
                    throw new ArgumentException("All non-negative dimensions must be positive.");

                else
                    knownProduct *= indices[i];
            }

            if (totalElements % knownProduct != 0)
                throw new ArgumentException("Cannot infer dimension: total elements not divisible by known dimensions.");

            // Calculate inferred dimension
            indices[minusOneIndex] = (int)(totalElements / knownProduct);
        }
        else
        {
            // Verify total elements match
            long product = 1;
            foreach (var dim in indices)
                product *= dim;

            if (product != totalElements)
                throw new ArgumentException("Specified dimensions do not match tensor's total elements.");
        }

        tensor.Reshape(new TensorShape(indices));
    }

    public static void SetRange<T>(this Tensor<T> tensor, Tensor<T> value, params Range[] ranges) where T : unmanaged
    {
        tensor.Transform(value, (cur, val) =>
        {
            cur[ranges] = val;

            return cur;
        }, true);
    }

    public static Tensor<T> Concat<T>(this IReadOnlyList<Tensor<T>> tensors, int dim = 0) where T : unmanaged
    {
        if (tensors == null || tensors.Count == 0)
            return new Tensor<T>(new TensorShape());

        var graph = new FunctionalGraph();
        var args = new FunctionalTensor[tensors.Count];
        for (int i = 0; i < args.Length; i++)
            args[i] = graph.AddInput<T>(tensors[i].shape);

        var model = graph.Compile(Functional.Concat(args, dim));
        using var worker = new Worker(model, BackendType.CPU);
        worker.Schedule(tensors.ToArray());

        return worker.PeekOutput().ReadbackAndClone() as Tensor<T>;
    }
}