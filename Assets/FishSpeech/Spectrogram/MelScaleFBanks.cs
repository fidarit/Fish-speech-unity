using Unity.InferenceEngine;
using Unity.Mathematics;

public static class MelScaleFBanks
{
    /// <summary>
    /// Create a frequency bin conversion matrix
    /// </summary>
    /// <param name="nFreqs">Number of frequencies to highlight/apply</param>
    /// <param name="nMels">Number of mel filterbanks</param>
    /// <param name="fMin">Minimum frequency (Hz)</param>
    /// <param name="fMax">Maximum frequency (Hz)</param>
    /// <param name="sampleRate">Sample rate of the audio waveform</param>
    /// <param name="useSlaneyNorm">If true, divide the triangular mel weights by the width of the mel band (area normalization)</param>
    /// <param name="useSlaneyScale">If true, uses Slaney scale, else htk</param>
    /// <returns>Triangular filter banks of size (<paramref name="nFreqs"/>, <paramref name="nMels"/>) 
    /// meaning number of frequencies to highlight/apply to x the number of filterbanks</returns>
    public static Tensor<float> CreateMelFilterbank(
        int nFreqs, int nMels, float fMin, float fMax, int sampleRate, 
        bool useSlaneyNorm = false, bool useSlaneyScale = false)
    {
        // freq bins
        var allFreqs = Functional.LinSpace(0, sampleRate / 2, nFreqs);

        // calculate mel freq bins
        float melMin = useSlaneyScale ? SlaneyMel(fMin) : HtkMel(fMin);
        float melMax = useSlaneyScale ? SlaneyMel(fMax) : HtkMel(fMax);

        var melPoints = Functional.LinSpace(melMin, melMax, nMels + 2);
        var freqPoints = useSlaneyScale ? SlaneyMelToHz(melPoints) : HtkMelToHz(melPoints);

        var fb = CreateTriangularFilterbank(allFreqs, freqPoints);

        if (useSlaneyNorm)
        {
            var eNorm = 2f / (freqPoints[2..(nMels + 2)] - freqPoints[..nMels]);
            fb *= eNorm.Unsqueeze(0);
        }

        var graph = new FunctionalGraph();
        var model = graph.Compile(fb);
        using var worker = new Worker(model, BackendType.CPU);

        worker.Schedule();

        return worker.PeekOutput().ReadbackAndClone() as Tensor<float>;
    }

    private static float HtkMel(float freq)
    {
        return 2595f * math.log10(1f + freq / 700f);
    }

    private static float SlaneyMel(float freq)
    {
        var f_min = 0f;
        var f_sp = 200f / 3;

        var mels = (freq - f_min) / f_sp;

        // Fill in the log-scale part
        var min_log_hz = 1000f;
        var min_log_mel = (min_log_hz - f_min) / f_sp;
        var logstep = math.log(6.4f) / 27f;

        if (freq >= min_log_hz)
            mels = min_log_mel + math.log(freq / min_log_hz) / logstep;

        return mels;
    }

    private static FunctionalTensor HtkMelToHz(FunctionalTensor mel)
    {
        var ten = Functional.Full(new int[0], 10f);
        return 700f * (Functional.Pow(ten, mel / 2595f) - 1f);
    }

    private static FunctionalTensor SlaneyMelToHz(FunctionalTensor mels)
    {
        var f_min = 0f;
        var f_sp = 200f / 3;
        var freqs = f_min + f_sp * mels;

        // Fill in the log-scale part
        var min_log_hz = 1000f;
        var min_log_mel = (min_log_hz - f_min) / f_sp;
        var logstep = math.log(6.4f) / 27f;

        var cond = mels >= min_log_mel;
        var repl = min_log_hz * Functional.Exp(logstep * (mels - min_log_mel));
        freqs = Functional.Where(cond, repl, freqs);

        return freqs;
    }

    private static FunctionalTensor CreateTriangularFilterbank(FunctionalTensor allFreqs, FunctionalTensor freqPoints)
    {
        // Adopted from Librosa
        // calculate the difference between each filter mid point and each stft freq point in hertz
        var freqDiffs = freqPoints[1..] - freqPoints[..^1]; // (n_filter + 1)
        var slopes = freqPoints.Unsqueeze(0) - allFreqs.Unsqueeze(1);  // (n_freqs, n_filter + 2)

        // create overlapping triangles
        var zero = Functional.Zeros(new[] { 1 }, DataType.Float);
        var downSlopes = -1f * slopes[.., ..^2] / freqDiffs[..^1];  // (n_freqs, n_filter)
        var upSlopes = slopes[.., 2..] / freqDiffs[1..];            // (n_freqs, n_filter)

        return Functional.Max(zero, Functional.Min(downSlopes, upSlopes));
    }
}