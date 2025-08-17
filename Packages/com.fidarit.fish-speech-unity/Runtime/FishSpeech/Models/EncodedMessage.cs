using System.Collections.Generic;

public class EncodedMessage
{
    public int[] Tokens;
    public int[] Labels;
    public bool[] VqMaskTokens;
    public bool[] VqMaskLabels;
    public List<int[][]> VqParts;
    public bool[] VqRequireLosses;

    public EncodedMessage(int[] tokens, int[] labels, bool[] vqMaskTokens, bool[] vqMaskLabels, List<int[][]> vqParts, bool[] vqRequireLosses)
    {
        Tokens = tokens;
        Labels = labels;
        VqMaskTokens = vqMaskTokens;
        VqMaskLabels = vqMaskLabels;
        VqParts = vqParts;
        VqRequireLosses = vqRequireLosses;
    }
}
