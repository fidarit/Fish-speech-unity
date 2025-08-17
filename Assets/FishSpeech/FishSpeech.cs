using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Networking;
using DeviceType = Unity.InferenceEngine.DeviceType;

public class FishSpeech : IDisposable
{
    public const int CodebooksNum = 8;
    public const int MaxSeqLen = 1024 * 8;

    private readonly string _checkpointPath = Path.Combine(Application.persistentDataPath, "checkpoints", "fish-speech-1.5");
    private readonly bool _streaming;

    private readonly VQManager _vqManager;
    private readonly ReferenceLoader _referenceLoader;
    private readonly Llama _llama;
    private readonly Text2Semantic _text2Semantic;

    private FishTokenizer _tokenizer;

    private bool _isReady = false;

    public FishSpeech(ModelAsset encoderModel, ModelAsset decoderModel, ModelAsset llamaModel, 
        string device = "cuda", bool streaming = false,
        float topP = 0.7f,
        float temperature = 0.7f,
        float repetitionPenalty = 1.2f)
    {
        // Validate parameters
        if (topP <= 0 || topP > 1) throw new ArgumentException("topP must be in (0, 1]");
        if (repetitionPenalty <= 0 || repetitionPenalty >= 2) throw new ArgumentException("repetition_penalty must be in (0, 2)");
        if (temperature <= 0 || temperature >= 2) throw new ArgumentException("temperature must be in (0, 2)");

        var deviceType = GetDeviceType(device);

        _streaming = streaming;
        _vqManager = new(encoderModel, decoderModel, deviceType);
        _referenceLoader = new(_vqManager);

        _llama = new(llamaModel, deviceType, temperature, topP, repetitionPenalty);
        _text2Semantic = new(_llama);
    }

    public void Dispose()
    {
        _vqManager.Dispose();
        _llama.Dispose();
    }

    public async Awaitable Initialize(CancellationToken cancellationToken = default)
    {
        if (_isReady)
            return;

        Directory.CreateDirectory(_checkpointPath);
        await LoadOrDownloadModels(cancellationToken);

        _tokenizer = new FishTokenizer(Path.Combine(_checkpointPath, "tokenizer.tiktoken"));
        _text2Semantic.Initialize(_tokenizer);

        _isReady = true;
    }

    /// <summary>
    /// Generates speech from text.
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="referenceAudio"></param>
    /// <param name="referenceAudioText"></param>
    /// <param name="maxNewTokens">Maximum number of generated tokens.</param>
    /// <param name="chunkLength">Length of iterative prompt (in words).</param>
    /// <param name="useMemoryCache">Whether to use reference audio caching.</param>
    /// <returns>(sampleRate, waveform) - Tuple containing sample rate and audio waveform array.</returns>
    public async Awaitable<(int sampleRate, float[] audioData)> GenerateSpeech(
        string text,
        AudioClip referenceAudio,
        string referenceAudioText,
        int maxNewTokens = 1024,
        int chunkLength = 200,
        bool useMemoryCache = true,
        CancellationToken cancellationToken = default)
    {
        await Initialize(cancellationToken);
        
        var encodedPrompts = new List<Tensor<int>>
        {
            new Conversation(
                new Message(
                    role: "system",
                    parts: new List<IBasePart> { new TextPart("Speak out the provided text.") },
                    calLoss: false
                    )
            ).EncodeForInference(_tokenizer, CodebooksNum)
        };

        var refereceTokens = await _referenceLoader.LoadByHash(referenceAudio, useMemoryCache, cancellationToken);
        encodedPrompts.Add(EncodeTokens(referenceAudioText, refereceTokens));

        var texts = new List<string> { text };
        var encoded = texts.Select(t => EncodeTokens(t)).ToList();

        var globalEncoded = new List<Tensor<int>>();
        var generatedCodes = new List<int[]>();

        for (int segIdx = 0; segIdx < encoded.Count; segIdx++)
        {
            Debug.Log($"Generating sentence {segIdx + 1}/{encoded.Count}");

            globalEncoded.Add(encoded[segIdx]);

            // Select tokens within maxLength
            var lengths = globalEncoded.Select(s => s.shape[1]).Skip(1).Reverse();
            int count = 0;
            int i = 0;
            int promptLength = encodedPrompts.Sum(p => p.shape[1]);
            foreach (int length in lengths)
            {
                count += length;
                if (count + length > MaxSeqLen - 1024 - promptLength)
                {
                    break;
                }
                i++;
            }

            if (i != 0 && i % 2 == 0)
                i--;

            // Create partial encoded sequence
            List<Tensor<int>> partialEncoded = i < globalEncoded.Count - 2
                ? globalEncoded.Take(2).Concat(globalEncoded.Skip(globalEncoded.Count - i)).ToList()
                : globalEncoded.ToList();

            partialEncoded = encodedPrompts.Concat(partialEncoded).ToList();

            // Concatenate tokens
            using var catEncoded = partialEncoded.Concat(dim: 1);

            // Generate tokens
            float startTime = Time.realtimeSinceStartup;
            var generated = await _text2Semantic.Generate(catEncoded, maxNewTokens, cancellationToken);
            float duration = Time.realtimeSinceStartup - startTime;

            // Extract codes (skip first row and prompt tokens)
            int promptLen = catEncoded.shape[-1];
            int tokensGenerated = generated.shape[1] - promptLen;

            // Log performance
            float tokensPerSec = tokensGenerated / duration;
            Debug.Log($"Generated {tokensGenerated} tokens in {duration:F2} seconds, {tokensPerSec:F2} tokens/sec");

            using var codes = generated.Slice(1.., (promptLen + 1)..);

            // Store generated codes and decoded tokens
            generatedCodes.Add(codes.DownloadToArray());
            globalEncoded.Add(generated); // Keep <im_end> token
        }

        var segments = new List<float[]>();

        foreach (var genCode in generatedCodes)
            segments.Add(await _vqManager.DecodeVqTokens(genCode, cancellationToken));

        foreach (var obj in globalEncoded.Union(encodedPrompts))
            obj.Dispose();

        var audioData = segments.SelectMany(t => t).ToArray();
        return (VQManager.SampleRate, audioData);
    }


    private Tensor<int> EncodeTokens(string text, int[][] refTokens = null)
    {
        text = TextCleaner.CleanText(text);
        
        var messages = new List<Message>
        {
            new(role: "user",
                parts: new List<IBasePart> { new TextPart(text) },
                calLoss: false
            )
        };


        if (refTokens != null)
        {
            messages.Add(
                new Message(
                    role: "assistant",
                    parts: new List<IBasePart> { new TextPart("<|voice|>"), new VQPart(refTokens) },
                    calLoss: false
                )
            );
        }
        else
        {
            messages.Add(
                new Message(
                    role: "assistant",
                    parts: new List<IBasePart> { new TextPart("<|voice|>") },
                    calLoss: false,
                    addImEnd: false
                )
            );
        }


        var conversation = new Conversation(messages);

        return conversation.EncodeForInference(_tokenizer, CodebooksNum);
    }

    private static DeviceType GetDeviceType(string device)
    {
        if (device == "cuda" && !SystemInfo.supportsComputeShaders)
        {
            Debug.Log("CUDA not available, using CPU.");
            device = "cpu";
        }

        return device switch
        {
            "cuda" or "gpu" => DeviceType.GPU,
            _ => DeviceType.CPU,
        };
    }

    private async Awaitable LoadOrDownloadModels(CancellationToken cancellationToken)
    {
        string[] modelFiles = { 
           // "model.pth",
            "tokenizer.tiktoken", "config.json", 
           // "firefly-gan-vq-fsq-8x1024-21hz-generator.pth" 
        };

        foreach (string file in modelFiles)
        {
            cancellationToken.ThrowIfCancellationRequested();

            string filePath = Path.Combine(_checkpointPath, file);
            if (File.Exists(filePath))
            {
                Debug.Log($"{file} exists, skipping download.");
                return;
            }

            Debug.Log($"{file} not found, downloading...");

            const string repoId = "fishaudio/fish-speech-1.5";

            string url = $"https://huggingface.co/{repoId}/resolve/main/{file}";
            using var request = UnityWebRequest.Get(url);

            await request.SendWebRequest();

            if (request.result == UnityWebRequest.Result.Success)
            {
                await File.WriteAllBytesAsync(filePath, request.downloadHandler.data, cancellationToken);
                Debug.Log($"File downloaded: {filePath}");
            }
            else
            {
                Debug.LogError($"Download failed: {request.error}");
            }
        }
    }
}