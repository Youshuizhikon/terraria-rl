using System;
using System.IO;

namespace TerrariaRLBridge.Common
{
    /// <summary>
    /// Tiny thread-safe file logger. tModLoader's own log is not enough because
    /// TCP traces are high volume and we want them in one predictable place.
    /// </summary>
    internal static class RlLog
    {
        private static readonly object Gate = new object();
        private static string _path;
        private static bool _enabled = true;

        public static string LogPath => _path;

        public static void Init()
        {
            try
            {
                string baseDir;
                try
                {
                    baseDir = Terraria.Main.SavePath;
                }
                catch
                {
                    baseDir = null;
                }

                if (string.IsNullOrEmpty(baseDir))
                {
                    baseDir = System.IO.Path.Combine(
                        Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
                        "My Games", "Terraria", "tModLoader");
                }

                var dir = System.IO.Path.Combine(baseDir, "Logs");
                Directory.CreateDirectory(dir);
                _path = System.IO.Path.Combine(dir, "TerrariaRLBridge.log");
                File.WriteAllText(_path, "=== Terraria RL Bridge " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + " ===\n");
            }
            catch
            {
                _path = null;
                _enabled = false;
            }
        }

        public static void Shutdown()
        {
            _enabled = false;
        }

        public static void Info(string msg) => Write("INFO", msg);
        public static void Warn(string msg) => Write("WARN", msg);
        public static void Error(string msg) => Write("ERR ", msg);

        private static void Write(string level, string msg)
        {
            if (!_enabled || _path == null)
            {
                return;
            }

            var line = "[" + DateTime.Now.ToString("HH:mm:ss.fff") + "] " + level + " " + msg + "\n";
            try
            {
                lock (Gate)
                {
                    File.AppendAllText(_path, line);
                }
            }
            catch
            {
                // Never let logging take the game down.
            }
        }
    }
}
