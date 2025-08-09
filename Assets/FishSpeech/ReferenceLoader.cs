using System.Collections.Generic;
using System.Threading.Tasks;
using UnityEngine;

public class ReferenceLoader
{
    private readonly VQManager _vqManager;
    private readonly Dictionary<int, int[][]> _refByHash = new();

    public ReferenceLoader(VQManager vqManager)
    {
        _vqManager = vqManager;
    }

    public async Task<int[][]> LoadByHash(AudioClip refAudio, bool useCache)
    {
        var audioId = refAudio.GetInstanceID();

        if (!useCache || !_refByHash.ContainsKey(audioId))
        {
            var promtTokens = await _vqManager.EncodeReference(refAudio);
            _refByHash[audioId] = promtTokens;

            return promtTokens;
        }
        else
        {
            return _refByHash[audioId];
        }
    }
}