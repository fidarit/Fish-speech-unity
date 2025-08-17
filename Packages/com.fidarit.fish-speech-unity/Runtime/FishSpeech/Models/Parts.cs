public interface IBasePart
{

}

public class VQPart : IBasePart
{
    public int[][] Codes; // Shape: [numCodebooks, length]
    public VQPart(int[][] codes) => Codes = codes;
}

public class TextPart : IBasePart
{
    public string Text;
    public TextPart(string text) => Text = text;
}
