using System;
using Microsoft.Xna.Framework;
using Terraria;

namespace TerrariaRLBridge.Bridge
{
    /// <summary>
    /// Movement helpers. Terraria 1.4.4 has no public "on ground" flag, so we
    /// test the solid tile just below the player's feet. This is also used for
    /// the observation, so the policy sees a trustworthy grounded signal.
    /// </summary>
    internal static class Physics
    {
        /// <summary>Velocity below which the player is considered vertically at rest.</summary>
        private const float StillEpilogue = 0.01f;

        public static bool OnSolidGround(Player p)
        {
            if (p == null || p.dead || p.velocity.Y != 0f)
            {
                return false;
            }

            var tx = (int)((p.position.X + p.width * 0.5f) / 16f);
            var ty = (int)((p.position.Y + p.height + 2f) / 16f);
            if (tx < 0 || tx >= Main.maxTilesX || ty < 0 || ty >= Main.maxTilesY)
            {
                return false;
            }

            var t = Main.tile[tx, ty];
            if (!t.HasTile)
            {
                return false;
            }

            var type = t.TileType;
            return type < Main.tileSolid.Length && (Main.tileSolid[type] || Main.tileSolidTop[type]);
        }

        public static bool AtRest(Player p) => Math.Abs(p.velocity.Y) < StillEpilogue;

        public static Vector2 FeetPosition(Player p) => new Vector2(p.position.X + p.width * 0.5f, p.position.Y + p.height);
    }
}
