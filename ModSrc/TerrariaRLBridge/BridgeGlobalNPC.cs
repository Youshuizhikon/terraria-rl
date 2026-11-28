using System.Collections.Generic;
using Terraria;
using Terraria.DataStructures;
using Terraria.ID;
using Terraria.ModLoader;
using TerrariaRLBridge.Bridge;

namespace TerrariaRLBridge
{
    /// <summary>
    /// World-side interference for the training environment: no random spawns,
    /// boss HP scaling for the curriculum, and win detection.
    /// </summary>
    public class BridgeGlobalNPC : GlobalNPC
    {
        public override void EditSpawnRate(Player player, ref int spawnRate, ref int maxSpawns)
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ModifiesWorld)
            {
                return;
            }

            spawnRate = int.MaxValue;
            maxSpawns = 0;
        }

        public override void EditSpawnPool(IDictionary<int, float> pool, NPCSpawnInfo spawnInfo)
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ModifiesWorld)
            {
                return;
            }

            pool.Clear();
        }

        public override void OnSpawn(NPC npc, IEntitySource source)
        {
            BridgeMod.Instance?.Session?.OnNpcSpawn(npc);
        }

        public override void OnKill(NPC npc)
        {
            BridgeMod.Instance?.Session?.OnNpcKilled(npc);
        }
    }
}
