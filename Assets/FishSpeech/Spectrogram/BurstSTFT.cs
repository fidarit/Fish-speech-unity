using System;
using System.Collections.Generic;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

/// <summary>
/// Returns onesided complex spectrum (float2: re,im).
/// </summary>
public sealed class BurstSTFT : IDisposable
{
    private readonly int _nfft;
    private readonly int _halfN;
    private readonly int _log2N;

    // twiddles for full FFT length stored once (size nfft/2)
    private NativeArray<float2> _twiddles;
    // bit reversal table (size nfft)
    private NativeArray<int> _bitrev;

    private readonly List<IDisposable> _tempDisposables = new();

    private bool _disposed;

    public BurstSTFT(int n_fft)
    {
        if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0)
            throw new ArgumentException("n_fft must be positive power of two.");

        _nfft = n_fft;
        _halfN = n_fft / 2;
        _log2N = (int)math.log2(n_fft);

        _twiddles = new NativeArray<float2>(_nfft / 2, Allocator.Persistent);
        BuildTwiddles();

        _bitrev = new NativeArray<int>(_nfft, Allocator.Persistent);
        BuildBitrev();
    }

    /// <summary>
    /// Schedule a staged STFT. Output is a NativeArray<float2> of length frames * bins (bins = nfft/2+1).
    /// Caller must Dispose output when done.
    /// This method returns a JobHandle that represents completion of the full pipeline.
    /// </summary>
    public JobHandle ScheduleSTFT(
        NativeArray<float> y,          // input samples
        int hopLength,
        int winLength,
        bool center,
        bool onesided,
        out NativeArray<float2> output, // length frames * bins
        Allocator outputAllocator = Allocator.Persistent,
        NativeArray<float> window = default,     // if not created -> Hann used
        JobHandle dependency = default)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(BurstSTFT));
        if (winLength <= 0 || winLength > _nfft) throw new ArgumentException("winLength must be >0 and <= n_fft");
        if (hopLength <= 0) throw new ArgumentException("hopLength must be >0");
        if (!onesided) throw new NotSupportedException("Only onesided=true is supported in this implementation.");

        // prepare window (full nfft)
        bool winTemp = false;
        NativeArray<float> winFull = window;
        if (!winFull.IsCreated)
        {
            winFull = new NativeArray<float>(_nfft, Allocator.TempJob);
            int left = (_nfft - winLength) / 2;
            for (int i = 0; i < _nfft; ++i) winFull[i] = 0f;
            for (int i = 0; i < winLength; ++i)
                winFull[left + i] = 0.5f * (1f - math.cos(2f * math.PI * i / (winLength - 1)));
            winTemp = true;
        }
        else
        {
            // embed provided window into nfft centered buffer
            var tmp = new NativeArray<float>(_nfft, Allocator.TempJob);
            int left = (_nfft - winLength) / 2;
            for (int i = 0; i < left; ++i) tmp[i] = 0f;
            for (int i = 0; i < winLength; ++i) tmp[left + i] = window[i];
            for (int i = left + winLength; i < _nfft; ++i) tmp[i] = 0f;
            winFull = tmp;
            winTemp = true;
        }

        // padding
        NativeArray<float> padded = default;
        if (center)
        {
            int padLeft = (winLength - hopLength) / 2;
            int padRight = (winLength - hopLength + 1) / 2;

            int L = y.Length;
            int newL = L + padLeft + padRight;
            padded = new NativeArray<float>(newL, Allocator.TempJob);
            NativeArray<float>.Copy(y, 0, padded, padLeft, L);

            for (int i = 0; i < padLeft; ++i)
            {
                int src = padLeft * 2 - i;
                src = math.min(src, newL - 1);
                padded[i] = padded[src];
            }

            for (int i = 0; i < padRight; ++i)
            {
                int src = newL - padRight - 2 - i;
                src = math.max(src, 0);
                padded[newL - i - 1] = padded[src];
            }
        }
        else
        {
            padded = new NativeArray<float>(y, Allocator.TempJob);
        }

        if (padded.Length < _nfft)
        {
            // nothing to do
            if (winTemp) winFull.Dispose();
            padded.Dispose();
            output = new NativeArray<float2>(0, outputAllocator);
            return dependency;
        }

        _tempDisposables.Add(winFull);
        _tempDisposables.Add(padded);

        int frames = 1 + (padded.Length - _nfft) / hopLength;
        int bins = _halfN + 1;
        output = new NativeArray<float2>(frames * bins, outputAllocator);

        // process batches sequentially
        JobHandle lastHandle = dependency;

        var work = new NativeArray<float2>(frames * _nfft, Allocator.TempJob);

        // 1) FramePrepJob: fill work with bitrev-copied windowed real inputs
        var prepJob = new FramePrepJob
        {
            padded = padded,
            win = winFull,
            bitrev = _bitrev,
            nfft = _nfft,
            hop = hopLength,
            work = work
        };

        lastHandle = prepJob.Schedule(frames, 32, lastHandle);

        // 2) DFT passes: for each stage len=2..nfft do PassJob over work buffer
        // We'll schedule DftPassJob for each stage (single job across entire batch) to preserve locality.
        int stage = 0;
        for (int len = 2; len <= _nfft; len <<= 1, ++stage)
        {
            var passJob = new DftStageJob
            {
                work = work,
                nfft = _nfft,
                len = len,
                twiddles = _twiddles,
                size = frames
            };
            // single job (IJob) since it internally loops over frames and blocks; compile synchronous for burst
            lastHandle = passJob.Schedule(lastHandle);
        }

        // 3) Postprocess: copy onesided bins from work to global output
        var post = new PostprocessJob
        {
            work = work,
            nfft = _nfft,
            bins = bins,
            frames = frames,
            output = output
        };

        lastHandle = post.Schedule(frames, 32, lastHandle);

        // return the overall handle; output buffer is filled once job completes
        return lastHandle;
    }

    public void CleanupTempData()
    {
        for (int i = 0; i < _tempDisposables.Count; i++)
            _tempDisposables[i].Dispose();

        _tempDisposables.Clear();
    }

    private void BuildTwiddles()
    {
        for (int k = 0; k < _nfft / 2; ++k)
        {
            float a = -2f * math.PI * k / _nfft;
            _twiddles[k] = new float2(math.cos(a), math.sin(a));
        }
    }

    private void BuildBitrev()
    {
        for (int i = 0; i < _nfft; ++i)
            _bitrev[i] = BitReverse(i, _log2N);
    }

    private static int BitReverse(int x, int bits)
    {
        int y = 0;
        for (int i = 0; i < bits; ++i)
        {
            y = (y << 1) | (x & 1);
            x >>= 1;
        }
        return y;
    }

    // Stage 1: prepare frames (bit-reversal copy)
    [BurstCompile(CompileSynchronously = true)]
    private struct FramePrepJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float> padded; // padded signal
        [ReadOnly] public NativeArray<float> win;    // window length nfft
        [ReadOnly] public NativeArray<int> bitrev;  // bitrev table length nfft

        public int nfft;
        public int hop;

        [NativeDisableParallelForRestriction]
        [WriteOnly] public NativeArray<float2> work; // length frames * nfft; each frame occupies [f*nfft .. f*nfft+nfft)

        public void Execute(int frameIdx)
        {
            int baseOut = frameIdx * nfft;
            int offset = frameIdx * hop;

            // for each i in 0..nfft-1: place sample*window into work[bitrev[i]]
            for (int i = 0; i < nfft; ++i)
            {
                float re = padded[offset + i] * win[i];
                int j = bitrev[i];
                work[baseOut + j] = new float2(re, 0f);
            }
        }
    }

    // Stage 2: one DFT stage (len). Operates on whole batch work buffer.
    // We'll implement as IJob to avoid too-fine-grained scheduling; it loops internal blocks and frames.
    [BurstCompile(CompileSynchronously = true)]
    private struct DftStageJob : IJob
    {
        [NativeDisableParallelForRestriction]
        public NativeArray<float2> work; // frames * nfft
        [ReadOnly] public NativeArray<float2> twiddles; // nfft/2
        public int nfft;
        public int len; // current butterfly length
        public int size;

        public void Execute()
        {
            int half = len >> 1;
            int step = nfft / len; // twiddle step
            // for each frame in batch
            for (int f = 0; f < size; ++f)
            {
                int baseIdx = f * nfft;
                for (int i = 0; i < nfft; i += len)
                {
                    int tw = 0;
                    int off = baseIdx + i;
                    for (int j = 0; j < half; ++j)
                    {
                        float2 u = work[off + j];
                        float2 v = work[off + j + half];
                        var w = twiddles[tw];
                        // v * w
                        float2 vrot = new float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
                        work[off + j] = new float2(u.x + vrot.x, u.y + vrot.y);
                        work[off + j + half] = new float2(u.x - vrot.x, u.y - vrot.y);
                        tw += step;
                    }
                }
            }
        }
    }

    // Stage 3: write onesided bins in transposed layout: [bin, frame]
    [BurstCompile(CompileSynchronously = true)]
    private struct PostprocessJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float2> work; // frames * nfft
        public int nfft;
        public int bins; // nfft/2+1
        public int frames;
        [NativeDisableParallelForRestriction] public NativeArray<float2> output; // bins*frames

        public void Execute(int frameIdx)
        {
            int baseWork = frameIdx * nfft;

            for (int k = 0; k < bins; ++k)
            {
                output[k * frames + frameIdx] = work[baseWork + k];
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        CleanupTempData();

        if (_twiddles.IsCreated) 
            _twiddles.Dispose();

        if (_bitrev.IsCreated)
            _bitrev.Dispose();

        _disposed = true;
    }
}
