using Terraria;
using Terraria.ID;
using TerrariaRLBridge.Common;

namespace TerrariaRLBridge.Bridge
{
    /// <summary>
    /// The fixed, deterministic loadout every episode starts with. The point of
    /// RL here is learning to *move*, not to solve the inventory: gear is fixed
    /// so the environment is stationary.
    ///
    /// Mobility (run speed + double jump) is implemented by the mod instead of
    /// through accessories, because 1.4.4.9 has no separate accessory array and
    /// we do not want the player's own gear to leak into the training env.
    ///
    /// Max life is granted through <c>ModPlayer.ModifyMaxStats</c>
    /// (see BridgePlayer), not by writing <c>statLifeMax</c>: the game recomputes
    /// the derived max every tick, so manually poked values are silently
    /// overwritten (that bug cost a whole debugging round).
    /// </summary>
    internal static class Loadout
    {
        public const int BaseLife = 100;
        public const int MaxLife = 400;

        /// <summary>15 life crystals is exactly 100 + 15*20 = 400 max life.</summary>
        public const int LifeCrystalsForMax = 15;

        public const float SpeedMultiplier = 1.25f;
        public const float JumpVelocity = -6.5f;
        public const float ExtraJumpVelocity = -7.6f;

        public static void Apply(Player p)
        {
            // Molten set is the standard late-pre-hardmode loadout, which is the
            // realistic gear for a Master-mode Skeletron attempt.
            p.armor[0] = ItemOf(ItemID.MoltenHelmet);
            p.armor[1] = ItemOf(ItemID.MoltenBreastplate);
            p.armor[2] = ItemOf(ItemID.MoltenGreaves);

            // Wipe everything in slots 3..19 (vanity armor + accessory slots) so
            // the character's existing gear can never change the physics.
            for (var i = 3; i < p.armor.Length; i++)
            {
                p.armor[i] = new Item();
            }

            p.inventory[0] = ItemOf(ItemID.MoltenFury);
            p.selectedItem = 0;

            p.statMana = p.statManaMax = 100;
            p.noFallDmg = true;

            // The engine derives statLifeMax from the consumed-crystal count every
            // tick, so writing statLifeMax directly is silently overwritten. This
            // is the field that actually feeds it (and it is persisted on the
            // training character - that is fine, it is a throwaway character).
            SetMaxLifeInputs(p);

            ClearBuffs(p);
            Buff(p, BuffID.Ironskin);
            Buff(p, BuffID.Regeneration);
            Buff(p, BuffID.Archery);
            Buff(p, BuffID.Swiftness);
            Buff(p, BuffID.WellFed);

            RlLog.Info("loadout applied (molten armor + molten fury, mod-side speed & double jump, arrow damage=" +
                       ArrowDamageForDifficulty() + ")");
        }

        /// <summary>
        /// Per-arrow base damage by difficulty -- the training loadout's DPS knob.
        ///
        /// With the old value (34 on Master) the real-game policy could only kill
        /// bosses up to ~55% of Master Skeletron's HP: a full-HP kill needs ~68 s of
        /// sustained output while the policy's survivable window is 30-45 s
        /// (measured: 84/257 wins at hp 0.30-0.60, 0 wins above 0.60).
        /// Molten Fury is a pre-hardmode bow, so Master Skeletron is normally fought
        /// with hardmode-grade output anyway; 68 makes the full-HP kill fit inside
        /// the survivable window.
        /// </summary>
        public static int ArrowDamageForDifficulty()
        {
            return Terraria.Main.masterMode ? 68 : 52;
        }

        /// <summary>Keep the derived max-life inputs pinned to 400 HP.</summary>
        public static void SetMaxLifeInputs(Player p)
        {
            if (p.ConsumedLifeCrystals != LifeCrystalsForMax)
            {
                p.ConsumedLifeCrystals = LifeCrystalsForMax;
            }

            if (p.ConsumedLifeFruit != 0)
            {
                p.ConsumedLifeFruit = 0;
            }
        }

        /// <summary>Fill the player to his effective maximum.</summary>
        public static void Heal(Player p)
        {
            p.statLife = p.statLifeMax2 > 0 ? p.statLifeMax2 : MaxLife;
        }

        public static Item ItemOf(int type)
        {
            var item = new Item();
            item.SetDefaults(type);
            return item;
        }

        private static void Buff(Player p, int type, int time = 36000)
        {
            try
            {
                p.AddBuff(type, time, true);
            }
            catch
            {
                // Buff ids can move between versions; a missing buff is not fatal.
            }
        }

        private static void ClearBuffs(Player p)
        {
            if (p.buffType == null)
            {
                return;
            }

            for (var i = 0; i < p.buffType.Length; i++)
            {
                p.buffType[i] = 0;
                if (p.buffTime != null && i < p.buffTime.Length)
                {
                    p.buffTime[i] = 0;
                }
            }
        }
    }
}
