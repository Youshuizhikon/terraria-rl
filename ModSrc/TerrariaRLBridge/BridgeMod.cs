using Terraria.ModLoader;
using TerrariaRLBridge.Bridge;
using TerrariaRLBridge.Common;

namespace TerrariaRLBridge
{
    public class BridgeMod : Mod
    {
        public static BridgeMod Instance { get; private set; }

        internal RlSession Session { get; private set; }

        public override void Load()
        {
            Instance = this;
            RlLog.Init();
            Session = new RlSession();
            RlLog.Info("Terraria RL Bridge loaded");
        }

        public override void Unload()
        {
            try
            {
                Session?.Shutdown();
            }
            catch
            {
                // ignored
            }

            Session = null;
            Instance = null;
            RlLog.Shutdown();
        }
    }
}
