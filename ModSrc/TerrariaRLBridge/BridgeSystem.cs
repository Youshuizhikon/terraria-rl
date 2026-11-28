using System.Collections.Generic;
using Terraria.ModLoader;
using Terraria.ModLoader.IO;
using Terraria.UI;
using TerrariaRLBridge.Bridge;

namespace TerrariaRLBridge
{
    public class BridgeSystem : ModSystem
    {
        private RlSession Session => BridgeMod.Instance?.Session;

        public override void OnWorldLoad() => Session?.OnWorldLoad();

        public override void OnWorldUnload() => Session?.OnWorldUnload();

        public override void PostUpdateEverything() => Session?.OnGameTick();

        public override void PostUpdateTime() => Session?.OnPostUpdateTime();

        /// <summary>Persist the platform geometry so later sessions reuse it.</summary>
        public override void SaveWorldData(TagCompound tag) => Session?.SaveWorldState(tag);

        public override void LoadWorldData(TagCompound tag) => Session?.LoadWorldState(tag);

        /// <summary>
        /// Draw-time frame hook. Unlike the world-update hooks this also fires
        /// while the game is paused, which is what keeps the bridge handshake and
        /// the stall diagnostics alive when something pauses the simulation.
        /// </summary>
        public override void ModifyInterfaceLayers(List<GameInterfaceLayer> layers) => Session?.OnFrame();
    }
}
