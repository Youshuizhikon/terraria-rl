using System;
using Microsoft.Xna.Framework;
using Terraria;
using Terraria.ID;
using TerrariaRLBridge.Common;

namespace TerrariaRLBridge.Bridge
{
    /// <summary>
    /// Flattens the WHOLE map into one huge flat dirt platform at the world's
    /// surface height, with no arena walls and no out-of-bounds play area.
    ///
    /// The platform geometry (centre tile + floor tile) is persisted in the world
    /// save through ModSystem.SaveWorldData/LoadWorldData. That matters: an earlier
    /// version derived the floor from Main.spawnTileY, and once the spawn tile had
    /// been corrupted by an older build, every later session dug the platform
    /// deeper underground (400k+ tiles cleared, 11 s freeze).
    ///
    /// Tile writes always go through WorldGen.KillTile / PlaceTile /
    /// EmptyLiquid: Main.tile[x, y] returns a copy and its setter is not public.
    /// </summary>
    internal sealed class Arena
    {
        public const int MapMargin = 12;
        /// <summary>How far above the platform we clear (covers hills, trees, sky islands).</summary>
        public const int ClearHeight = 340;

        private bool _hasGeometry;

        public int CenterTileX { get; private set; }
        public int FloorTileY { get; private set; }
        public bool Built { get; private set; }
        public bool HasGeometry => _hasGeometry;

        public float CenterX => CenterTileX * 16f + 8f;
        public float FloorY => FloorTileY * 16f;

        /// <summary>Restore previously persisted geometry (from the world save).</summary>
        public void SetGeometry(int centerTileX, int floorTileY)
        {
            CenterTileX = Clamp(centerTileX, 64, Math.Max(64, Main.maxTilesX - 64));
            FloorTileY = Clamp(floorTileY, 8, Math.Max(8, Main.maxTilesY - 8));
            _hasGeometry = true;
            Built = true; // trust the save; IsHealthy() verifies and repairs if needed
        }

        public void Invalidate()
        {
            Built = false;
            _hasGeometry = false;
            CenterTileX = 0;
            FloorTileY = 0;
        }

        public void Build()
        {
            var started = Environment.TickCount64;

            if (!_hasGeometry)
            {
                // First ever build in this world: derive the platform level from the
                // terrain surface at the map centre. (Main.worldSurface is the
                // "underground starts here" line, which is far below the real ground
                // - using it dug a 100-tile-deep crater across the whole map.)
                var cx = Main.maxTilesX / 2;
                var surface = FindSurfaceTileY(cx);
                if (surface <= 20 || surface >= Main.maxTilesY / 2)
                {
                    surface = Main.worldSurface > 8 ? (int)Main.worldSurface : Math.Max(64, Main.maxTilesY / 4);
                    RlLog.Warn("terrain scan failed, falling back to Main.worldSurface=" + (int)Main.worldSurface);
                }

                var floor = surface + 3;
                CenterTileX = Clamp(cx, 64, Main.maxTilesX - 64);
                FloorTileY = Clamp(floor, 8, Main.maxTilesY - 8);
                _hasGeometry = true;

                // Also repair the world spawn so vanilla respawn logic is sane.
                Main.spawnTileX = CenterTileX;
                Main.spawnTileY = FloorTileY - 1;
                RlLog.Info("platform geometry derived from terrain scan: centerX=" + CenterTileX +
                           " floorTileY=" + FloorTileY + " (surfaceTileY=" + surface + ")");
            }

            var cxTile = CenterTileX;
            var floorTile = FloorTileY;

            var oldSound = Main.soundVolume;
            var oldAmbient = Main.ambientVolume;
            Main.soundVolume = 0f;
            Main.ambientVolume = 0f;

            var killed = 0;
            var placed = 0;
            var drained = 0;
            try
            {
                var top = Math.Max(4, floorTile - ClearHeight);
                for (var x = MapMargin; x < Main.maxTilesX - MapMargin; x++)
                {
                    for (var y = top; y <= floorTile - 1; y++)
                    {
                        if (Main.tile[x, y].HasTile)
                        {
                            WorldGen.KillTile(x, y, false, false, true);
                            killed++;
                        }

                        if (Main.tile[x, y].LiquidAmount > 0)
                        {
                            WorldGen.EmptyLiquid(x, y);
                            drained++;
                        }
                    }
                }

                for (var x = MapMargin; x < Main.maxTilesX - MapMargin; x++)
                {
                    for (var y = floorTile; y <= floorTile + 1; y++)
                    {
                        if (Main.tile[x, y].LiquidAmount > 0)
                        {
                            WorldGen.EmptyLiquid(x, y);
                            drained++;
                        }

                        if (Main.tile[x, y].HasTile)
                        {
                            WorldGen.KillTile(x, y, false, false, true);
                        }

                        if (WorldGen.PlaceTile(x, y, TileID.Dirt, true, true))
                        {
                            placed++;
                        }
                    }
                }
            }
            finally
            {
                Main.soundVolume = oldSound;
                Main.ambientVolume = oldAmbient;
            }

            Built = true;
            var elapsed = Environment.TickCount64 - started;
            RlLog.Info("whole-map platform built: centerX=" + cxTile + " floorTileY=" + floorTile +
                       " widthTiles=" + (Main.maxTilesX - MapMargin * 2) +
                       " killed=" + killed + " drainedLiquid=" + drained +
                       " floorPlaced=" + placed + " in " + elapsed + "ms");
            LogSample();
        }

        /// <summary>First y (smallest) where the terrain is solid and stays solid below.</summary>
        private static int FindSurfaceTileY(int centerX)
        {
            for (var y = 8; y < Main.maxTilesY - 16; y++)
            {
                for (var dx = -6; dx <= 6; dx += 3)
                {
                    var x = centerX + dx;
                    if (x < 1 || x >= Main.maxTilesX - 1)
                    {
                        continue;
                    }

                    if (Main.tile[x, y].HasTile && Main.tile[x, y + 3].HasTile && Main.tile[x, y + 6].HasTile)
                    {
                        return y;
                    }
                }
            }

            return -1;
        }

        public bool IsHealthy()
        {
            if (!Built)
            {
                return false;
            }

            return IsHealthy(out _);
        }

        public bool IsHealthy(out string detail)
        {
            detail = "not built";
            if (!Built)
            {
                return false;
            }

            // Sample exactly the columns Build() writes: x in [MapMargin, maxTilesX -
            // MapMargin - 1]. Sampling one past the last written column used to fail
            // the health check forever and abort training.
            var width = Main.maxTilesX - MapMargin * 2;
            for (var i = 0; i <= 16; i++)
            {
                var x = MapMargin + (width - 1) * i / 16;
                if (x < 1 || x >= Main.maxTilesX - 1)
                {
                    continue;
                }

                if (!Main.tile[x, FloorTileY].HasTile)
                {
                    detail = "floor missing at x=" + x + " y=" + FloorTileY;
                    return false;
                }
            }

            for (var dy = 1; dy <= 6; dy++)
            {
                if (Main.tile[CenterTileX, FloorTileY - dy].HasTile)
                {
                    detail = "blocked above centre at y=" + (FloorTileY - dy);
                    return false;
                }
            }

            detail = "ok";
            return true;
        }

        public void LogSample()
        {
            if (!Built)
            {
                return;
            }

            var f = FloorTileY;
            var rightMost = Main.maxTilesX - MapMargin - 1;
            RlLog.Info("platform sample: centre(" + CenterTileX + ") floor-1=" + Describe(CenterTileX, f - 1) +
                       " floor0=" + Describe(CenterTileX, f) +
                       " floor1=" + Describe(CenterTileX, f + 1) +
                       " leftEdge=" + Describe(MapMargin, f) +
                       " rightEdge=" + Describe(rightMost, f));
        }

        private static string Describe(int x, int y)
        {
            if (x < 1 || x >= Main.maxTilesX - 1 || y < 1 || y >= Main.maxTilesY - 1)
            {
                return "oob";
            }

            var t = Main.tile[x, y];
            return t.HasTile ? ("type" + t.TileType) : "air";
        }

        public void PlacePlayer(Player player)
        {
            // Drop him from a few pixels above the floor and let gravity settle.
            var pos = new Vector2(CenterX - player.width * 0.5f, FloorY - player.height - 6f);
            player.position = pos;
            player.oldPosition = pos;
            player.velocity = Vector2.Zero;
            player.fallStart = (int)(pos.Y / 16f);
            player.SpawnX = CenterTileX;
            player.SpawnY = FloorTileY - 1;
            player.immune = true;
            player.immuneTime = 45;
            player.immuneNoBlink = true;
        }

        private static int Clamp(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
    }
}
