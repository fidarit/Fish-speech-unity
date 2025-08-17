using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;

public class test : MonoBehaviour
{
    [SerializeField] private ModelAsset _encoderModel;
    [SerializeField] private ModelAsset _decoderModel;    
    [SerializeField] private ModelAsset _llamaModel;
    
    [SerializeField] private AudioClip _refAudio;
    [Multiline] 
    [SerializeField] private string _retText;

    [Multiline]
    [SerializeField] private string _inputText = "А ты немного изменился";

    private AudioClip _result;
    private CancellationTokenSource _cancellationTokenSource;

    async void Start()
    {
        _cancellationTokenSource = new();
        using var fishSpeech = new FishSpeech(_encoderModel, _decoderModel, _llamaModel);

        (var sampleRate, var audioData) = await fishSpeech.GenerateSpeech(
            text: _inputText,
            referenceAudio: _refAudio,
            referenceAudioText: _retText,
            cancellationToken: _cancellationTokenSource.Token
            );

        _result = AudioClip.Create("PiperAudio", audioData.Length, 1, sampleRate, false);
        _result.SetData(audioData, 0);

        Play();
    }

    private void OnDestroy()
    {
        _cancellationTokenSource?.Cancel();
        _cancellationTokenSource?.Dispose();
    }

    [ContextMenu(nameof(Play))]
    public void Play()
    {
        if (_result != null)
            AudioSource.PlayClipAtPoint(_result, Vector3.zero);
    }
}
