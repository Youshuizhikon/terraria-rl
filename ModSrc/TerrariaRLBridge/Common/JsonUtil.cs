using System.Globalization;
using System.Text;
using Microsoft.Xna.Framework;

namespace TerrariaRLBridge.Common
{
    /// <summary>
    /// Minimal JSON helpers. We hand-build the state message instead of using a
    /// serializer so the hot path allocates almost nothing and so NaN/Infinity
    /// can never leak into the protocol.
    /// </summary>
    internal static class J
    {
        public static string F(float v)
        {
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                return "0";
            }

            return v.ToString("0.####", CultureInfo.InvariantCulture);
        }

        public static string Esc(string s)
        {
            if (string.IsNullOrEmpty(s))
            {
                return string.Empty;
            }

            var sb = new StringBuilder(s.Length + 8);
            foreach (var c in s)
            {
                switch (c)
                {
                    case '"':
                        sb.Append("\\\"");
                        break;
                    case '\\':
                        sb.Append("\\\\");
                        break;
                    case '\n':
                        sb.Append(' ');
                        break;
                    case '\r':
                        break;
                    default:
                        sb.Append(c);
                        break;
                }
            }

            return sb.ToString();
        }

        public static void AppendVec(StringBuilder sb, string key, Vector2 v)
        {
            sb.Append('"').Append(key).Append("\":{\"x\":").Append(F(v.X)).Append(",\"y\":").Append(F(v.Y)).Append('}');
        }

        public static void AppendFloat(StringBuilder sb, string key, float v)
        {
            sb.Append('"').Append(key).Append("\":").Append(F(v));
        }

        public static void AppendInt(StringBuilder sb, string key, long v)
        {
            sb.Append('"').Append(key).Append("\":").Append(v.ToString(CultureInfo.InvariantCulture));
        }

        public static void AppendBool(StringBuilder sb, string key, bool v)
        {
            sb.Append('"').Append(key).Append("\":").Append(v ? "true" : "false");
        }

        public static void AppendString(StringBuilder sb, string key, string v)
        {
            sb.Append('"').Append(key).Append("\":\"").Append(Esc(v)).Append('"');
        }
    }
}
