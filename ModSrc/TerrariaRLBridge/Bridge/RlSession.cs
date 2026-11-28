using System;
using System.Text;
using System.Threading;
using Microsoft.Xna.Framework;
using Newtonsoft.Json.Linq;
using Terraria;
using Terraria.DataStructures;
using Terraria.ID;
using Terraria.ModLoader;
using Terraria.ModLoader.IO;
using TerrariaRLBridge.Common;

namespace TerrariaRLBridge.Bridge
{
    internal enum SessionPhase
    {
        Idle = 0,
        Running = 1
    }

    /// <summary>
    /// The whole game-side state machine. Everything in here is executed on the
    /// game's main thread from ModSystem hooks; the only cross-thread contact is
    /// through WireServer's queues.
    /// </summary>
    internal sealed class RlSession
    {
        public const string Version = "0.1.0";

        private const int DefaultPort = 17555;
        private const float ArrowSpeed = 13f;
        private const int ArrowInterval = 10; // game ticks between auto-shots (~6/s)
        private const int BaseArrowDamage = 22;
        private const int DefaultDecisionTicks = 3;
        private const int DefaultTimeLimitTicks = 7200;
        private const int ClientSilenceTimeoutMs = 30000;
        private const int AwaitingActionTimeoutMs = 25000;
        /// <summary>The platform now spans the whole map; this is only a
        /// fall-out-of-the-world safety net, not an arena boundary.</summary>
        private const float OutOfBoundsPixels = 400000f;

        private static readonly int[] ProjIdx = new int[16];
        private static readonly float[] ProjDist = new float[16];

        private readonly WireServer _wire = new WireServer();
        private readonly Arena _arena = new Arena();
        private readonly StringBuilder _sb = new StringBuilder(4096);

        private bool _worldReady;
        private bool _wasConnected;
        private SessionPhase _phase = SessionPhase.Idle;

        private int _episode = -1;
        private int _decisionTicks = DefaultDecisionTicks;
        private int _timeLimitTicks = DefaultTimeLimitTicks;
        private float _hpScale = 1f;

        private int _moveDir;
        private bool _jumpPress;
        private bool _jumpPressedThisTick;
        private bool _extraJumpUsed;
        private int _ticksSinceReset;
        private int _fireTimer;

        private double _dmgDealt;
        private double _dmgTaken;
        private double _totalDealt;
        private double _totalTaken;
        private int _dmgTakenAccum;

        /// <summary>
        /// The player's HP as this environment sees it. We own it instead of
        /// trusting Player.statLife: this tModLoader build keeps re-deriving and
        /// clamping the displayed life, which was silently resetting the training
        /// character to 100 HP mid-episode. Damage comes from ModPlayer.OnHurt
        /// (post-defense), so the numbers are real.
        /// </summary>
        private int _hp;

        private float _prevBossHp;
        private int _prevPlayerHp;

        private bool _endRequested;
        private string _endResult;
        private int _errors;

        /// <summary>
        /// False between "boss spawned" and "boss is fully assembled (head + both
        /// hands)". The first observation is only sent once the boss is whole, so
        /// the learner's HP normalisation is computed against the real max HP.
        /// </summary>
        private bool _stepping;

        /// <summary>
        /// True while the mod has sent a state and is waiting for the client's
        /// action for it. The bridge is strictly request/response: we never emit
        /// another state until the previous one has been answered. Without this,
        /// the whole PPO update phase would silently pile up stale observations
        /// and the learner would train on a growing delay.
        /// </summary>
        private bool _awaitingAction;

        private int _headIndex = -1;
        private int _handIndex0 = -1;
        private int _handIndex1 = -1;
        private int _waitTicks;
        private int _port = DefaultPort;
        private int _timeLimitGameTicks;
        private float _dmgScale = 1f;
        private int _oobTeleports;
        private int _debugEpisodesLeft = 2;
        private int _debugTicksLeft;
        private int _frameCounter;
        private int _savedAutoPause = -1;
        private Terraria.Enums.FrameSkipMode _savedFrameSkip;
        private bool _frameSkipSaved;
        private long _lastGameTickMs;
        private long _lastStallWarnMs;
        private long _gameTicks;
        private static System.Reflection.MethodInfo _isActiveSetter;
        private static bool _isActiveSetterLookupDone;
        private long _lastEmitMs;
        private long _lastIdleActionMs;
        private string _lastStateJson;

        // Cached handshake data, written from the game thread and read from the
        // accept thread when a client connects.
        private string _helloWorld = string.Empty;
        private string _helloPlayer = string.Empty;
        private bool _helloArenaBuilt;
        private float _helloArenaCenter;
        private float _helloArenaFloor;

        public RlSession()
        {
            _wire.ClientConnected = SendHelloFromNetworkThread;
            _port = ResolvePort();
        }

        /// <summary>
        /// Bridge port. Defaults to 17555 so a single game just works; override
        /// with the TERRARIA_RL_PORT environment variable or a
        /// "-rlbridge-port N" command-line argument - that is what lets several
        /// game instances feed one parallel trainer.
        /// </summary>
        private static int ResolvePort()
        {
            try
            {
                var fromEnv = Environment.GetEnvironmentVariable("TERRARIA_RL_PORT");
                if (int.TryParse(fromEnv, out var envPort) && envPort > 0 && envPort < 65536)
                {
                    return envPort;
                }

                var args = Environment.GetCommandLineArgs();
                for (var i = 0; i < args.Length - 1; i++)
                {
                    if (args[i] == "-rlbridge-port" && int.TryParse(args[i + 1], out var argPort) &&
                        argPort > 0 && argPort < 65536)
                    {
                        return argPort;
                    }
                }
            }
            catch
            {
                // fall through to the default
            }

            return DefaultPort;
        }

        public bool ControlActive => _phase == SessionPhase.Running && _worldReady;
        public bool ModifiesWorld => _worldReady && _wire.Connected;

        /// <summary>True while the fixed +300 max-life bonus should be applied.</summary>
        public bool StatBonusActive => _worldReady;

        /// <summary>Multiplier applied to all incoming damage (curriculum).</summary>
        public float DamageScale => _dmgScale;

        public int MoveDir => _moveDir;

        /// <summary>Called from ModPlayer.OnHurt with the damage that was actually applied.</summary>
        public void OnPlayerHurt(int damage)
        {
            if (_phase != SessionPhase.Running || damage <= 0)
            {
                return;
            }

            _dmgTakenAccum += damage;
            _hp -= damage;
        }

        // ---------------------------------------------------------------- lifecycle

        public void Shutdown()
        {
            _phase = SessionPhase.Idle;
            _worldReady = false;
            _wire.Stop();
        }

        public void OnWorldLoad()
        {
            _worldReady = false;
            _phase = SessionPhase.Idle;
            _wire.Start(_port);
            _worldReady = true;
            _wasConnected = false;

            // Single-player Terraria pauses when the window loses focus (Auto
            // Pause). A background training run must keep simulating while the
            // player alt-tabs, so disable it for the session and restore it when
            // the world is left.
            _savedAutoPause = Main.autoPause ? 1 : 0;
            Main.autoPause = false;
            Main.gamePaused = false;

            // When the window loses focus, Terraria can fall back to "partial
            // updates" (draw only, no world simulation) unless frame skip is ON.
            // The trainer keeps running while the player alt-tabs, so force it on
            // (and restore the player's setting when the world is left).
            if (!_frameSkipSaved)
            {
                _savedFrameSkip = Main.FrameSkipMode;
                _frameSkipSaved = true;
            }

            Main.FrameSkipMode = Terraria.Enums.FrameSkipMode.On;
            _lastGameTickMs = Environment.TickCount64;

            _helloWorld = SafeWorldName();
            _helloPlayer = SafePlayerName();
            _helloArenaBuilt = false;
            _helloArenaCenter = 0f;
            _helloArenaFloor = 0f;

            RlLog.Info("world ready (autoPause was " + (_savedAutoPause == 1 ? "ON" : "off") + ", disabled for training)");
            RlLog.Info("bridge port: " + _port + " (override with TERRARIA_RL_PORT or -rlbridge-port)");
            RlLog.Info("world difficulty: expert=" + Main.expertMode + " master=" + Main.masterMode +
                       (Main.masterMode ? " (MASTER MODE TRAINING)" : " (NOT master mode)"));
        }

        public void OnWorldUnload()
        {
            _worldReady = false;
            _phase = SessionPhase.Idle;
            _arena.Invalidate();
            _helloArenaBuilt = false;
            _wire.Stop();
            if (_savedAutoPause >= 0)
            {
                Main.autoPause = _savedAutoPause == 1;
                _savedAutoPause = -1;
            }

            if (_frameSkipSaved)
            {
                Main.FrameSkipMode = _savedFrameSkip;
                _frameSkipSaved = false;
            }

            RlLog.Info("world unloaded (autoPause + frame skip restored)");
        }

        /// <summary>Persist the platform geometry into the world save.</summary>
        public void SaveWorldState(TagCompound tag)
        {
            try
            {
                if (_arena.Built && _arena.HasGeometry)
                {
                    tag["rlBuilt"] = true;
                    tag["rlCenterX"] = _arena.CenterTileX;
                    tag["rlFloorY"] = _arena.FloorTileY;
                    RlLog.Info("saved platform geometry to world data (centerX=" + _arena.CenterTileX +
                               " floorTileY=" + _arena.FloorTileY + ")");
                }
            }
            catch (Exception e)
            {
                RlLog.Warn("save world state failed: " + e.Message);
            }
        }

        /// <summary>Restore the platform geometry saved by an earlier session.</summary>
        public void LoadWorldState(TagCompound tag)
        {
            try
            {
                if (tag.ContainsKey("rlBuilt") && tag.GetBool("rlBuilt"))
                {
                    _arena.SetGeometry(tag.GetInt("rlCenterX"), tag.GetInt("rlFloorY"));
                    RlLog.Info("loaded platform geometry from world data (centerX=" + _arena.CenterTileX +
                               " floorTileY=" + _arena.FloorTileY + ")");
                }
            }
            catch (Exception e)
            {
                RlLog.Warn("load world state failed: " + e.Message);
            }
        }

        /// <summary>
        /// Runs from a draw-time hook, so it fires even while the game is paused.
        /// Used for the handshake, disconnect detection and stall diagnostics.
        /// </summary>
        public void OnFrame()
        {
            if (!_worldReady)
            {
                return;
            }

            _frameCounter++;

            if (!_wire.Connected && _wasConnected)
            {
                _wasConnected = false;
                if (_phase == SessionPhase.Running)
                {
                    AbortToIdle("client disconnected");
                }
            }
            else if (_wire.Connected && !_wasConnected)
            {
                _wasConnected = true;
            }

            // Anything that can pause the simulation is fatal to a training
            // session; keep forcing it off (autoPause is already off, this is
            // just belt and braces for a pause that started before we loaded).
            if (Main.gamePaused && !Main.gameMenu)
            {
                Main.gamePaused = false;
            }

            // Stall detector: if the bridge is connected but no world update has
            // run for a while, the game has dropped into draw-only frames because
            // the window is not active. Terraria derives Main.hasFocus from
            // Game.IsActive and skips the world update in that state, so keep
            // telling FNA that the window is active.
            var tickAge = Environment.TickCount64 - Interlocked.Read(ref _lastGameTickMs);
            if (_wire.Connected && tickAge > 1500)
            {
                if (Environment.TickCount64 - _lastStallWarnMs > 5000)
                {
                    _lastStallWarnMs = Environment.TickCount64;
                    RlLog.Warn("world updates stalled for " + tickAge + "ms (isActive=" + Main.instance.IsActive +
                               " focus=" + Main.hasFocus + " skip=" + Main.FrameSkipMode +
                               "); forcing IsActive");
                }

                Main.gamePaused = false;
                ForceWindowActive();
            }

            if (_wire.Connected)
            {
                // Keep the game thinking it owns the foreground; Terraria derives
                // Main.hasFocus from this and drops world simulation otherwise.
                ForceWindowActive();
            }

            // Watchdog: a PPO trainer pauses between rollouts to update the
            // network, and the fight keeps running meanwhile. If the client never
            // answers the last state (stall, crashed trainer, lost message), end
            // the episode cleanly so it gets a terminal state instead of hanging.
            if (_phase == SessionPhase.Running && _awaitingAction &&
                Environment.TickCount64 - _lastEmitMs > AwaitingActionTimeoutMs)
            {
                RlLog.Error("no action received for " + (Environment.TickCount64 - _lastEmitMs) +
                            "ms while awaiting one; ending the episode as timeout");
                try
                {
                    RequestEnd("timeout");
                    EndEpisode();
                }
                catch (Exception e)
                {
                    RlLog.Error("watchdog end failed: " + e.Message);
                }
            }

            if (_frameCounter % 300 == 0)
            {
                RlLog.Info("heartbeat: paused=" + Main.gamePaused +
                           " menu=" + Main.gameMenu +
                           " autoPause=" + Main.autoPause +
                           " isActive=" + Main.instance.IsActive +
                           " focus=" + Main.hasFocus +
                           " skip=" + Main.FrameSkipMode +
                           " tickAge=" + (Environment.TickCount64 - Interlocked.Read(ref _lastGameTickMs)) + "ms" +
                           " wire=" + _wire.Connected +
                           " phase=" + _phase +
                           " worldTime=" + J.F((float)Main.time));
            }
        }

        public void OnPostUpdateTime()
        {
            if (!ModifiesWorld)
            {
                return;
            }

            // Skeletron only spawns / fights at night. Freeze the night so a long
            // episode can never be interrupted by dawn.
            Main.dayTime = false;
            Main.time = 6000.0;
        }

        // ---------------------------------------------------------------- tick

        public void OnGameTick()
        {
            if (!_worldReady || Main.dedServ || Main.gameMenu)
            {
                return;
            }

            Interlocked.Increment(ref _gameTicks);
            Interlocked.Exchange(ref _lastGameTickMs, Environment.TickCount64);

            try
            {
                Pump();
                _errors = 0;
            }
            catch (Exception e)
            {
                RlLog.Error("tick exception: " + e);
                if (++_errors > 30)
                {
                    AbortToIdle("too many exceptions");
                    _errors = 0;
                }
            }
        }

        private void Pump()
        {
            while (_wire.TryReceive(out var line))
            {
                HandleLine(line);
            }

            if (!_wire.Connected)
            {
                return;
            }

            if (_phase != SessionPhase.Running)
            {
                return;
            }

            var p = Main.LocalPlayer;
            if (p == null || !p.active)
            {
                return;
            }

            if (Environment.TickCount64 - _wire.LastRxMs > ClientSilenceTimeoutMs)
            {
                RequestEnd("timeout");
            }

            EnsureBossRefs();

            // Do not start stepping until the player is standing on the arena
            // floor and Skeletron is fully assembled (hands are spawned by the
            // head's own AI a few ticks after the head appears).
            if (!_stepping)
            {
                _waitTicks++;
                var grounded = Physics.OnSolidGround(p);
                if ((_waitTicks >= 2 && _handIndex0 >= 0 && _handIndex1 >= 0 && grounded) || _waitTicks >= 90)
                {
                    if (_handIndex0 < 0 || _handIndex1 < 0)
                    {
                        RlLog.Warn("boss hands never appeared, starting anyway (win detection will be degraded)");
                    }

                    if (!grounded)
                    {
                        RlLog.Warn("player never landed on the arena floor, starting anyway (check the tile log)");
                    }

                    _stepping = true;
                    _waitTicks = 0;
                    _ticksSinceReset = 0;
                    _prevBossHp = BossHpSum();
                    _prevPlayerHp = p.statLife;
                    RlLog.Info("boss assembled: head=" + (_headIndex >= 0) +
                               " hand0=" + (_handIndex0 >= 0) + " hand1=" + (_handIndex1 >= 0) +
                               " totalMaxHp=" + BossMaxHpSum() +
                               " grounded=" + grounded +
                               " player=(" + J.F(p.position.X) + "," + J.F(p.position.Y) + ")" +
                               " life=" + p.statLife + "/" + p.statLifeMax2);
                    _arena.LogSample();
                    EmitState(false, null);
                    _awaitingAction = true;
                }

                return;
            }

            _ticksSinceReset++;

            if (_debugTicksLeft > 0)
            {
                _debugTicksLeft--;
                LogDebugTick(p);
            }
            TrackDamage(p);
            if (!p.dead)
            {
                FireTick(p);
            }

            // Keep the player from pausing the world with the inventory and from
            // getting random events during training.
            Main.playerInventory = false;
            Main.bloodMoon = false;
            Main.eclipse = false;
            Main.invasionType = 0;

            if (!_endRequested)
            {
                if (_hp <= 0)
                {
                    RequestEnd("death");
                }
                else if (p.dead || p.DeadOrGhost)
                {
                    RequestEnd("death");
                }
                else if (_ticksSinceReset >= _timeLimitGameTicks)
                {
                    RequestEnd("timeout");
                }
                else if (_ticksSinceReset > 15 && NpcAt(_headIndex) == null)
                {
                    // The head vanishing without OnKill means it despawned; that is
                    // an environment bug, but end the episode instead of hanging.
                    RlLog.Warn("Skeletron head disappeared without dying (despawned)");
                    RequestEnd("timeout");
                }
                else if (Math.Abs(p.Center.X - _arena.CenterX) > OutOfBoundsPixels ||
                         p.Center.Y > _arena.FloorY + OutOfBoundsPixels)
                {
                    // Never end the episode for leaving the arena. A free "timeout"
                    // is strictly better than the death penalty, and PPO found that
                    // exploit (round 2 of the first training run). Put the player
                    // back and keep the fight going instead.
                    _oobTeleports++;
                    if (_oobTeleports > 40)
                    {
                        RlLog.Warn("player left the arena " + _oobTeleports + " times; ending as death");
                        RequestEnd("death");
                    }
                    else
                    {
                        RlLog.Warn("player left the arena bounds (#" + _oobTeleports + "); teleporting back");
                        _arena.PlacePlayer(p);
                        _extraJumpUsed = false;
                    }
                }

                if (!_endRequested && !_awaitingAction && _ticksSinceReset % _decisionTicks == 0)
                {
                    EmitState(false, null);
                    _awaitingAction = true;
                }
            }

            if (_endRequested)
            {
                EndEpisode();
            }
        }

        /// <summary>
        /// FNA's <c>Game.IsActive</c> is what Terraria's <c>Main.hasFocus</c> (and
        /// therefore the world-update path) derives from. Its setter is
        /// non-public, so flip it via reflection. This is what lets training keep
        /// running while the player alt-tabs to another window.
        /// </summary>
        private static void ForceWindowActive()
        {
            if (!_isActiveSetterLookupDone)
            {
                _isActiveSetterLookupDone = true;
                try
                {
                    var prop = typeof(Microsoft.Xna.Framework.Game).GetProperty("IsActive");
                    _isActiveSetter = prop?.GetSetMethod(true);
                    RlLog.Info("Game.IsActive setter: " +
                               (_isActiveSetter == null
                                   ? "NOT FOUND (cannot force focus)"
                                   : "found (" + (_isActiveSetter.IsPublic ? "public" : "non-public") + ")"));
                }
                catch (Exception e)
                {
                    RlLog.Warn("Game.IsActive setter lookup failed: " + e.Message);
                }
            }

            try
            {
                if (_isActiveSetter != null && Main.instance != null && !Main.instance.IsActive)
                {
                    _isActiveSetter.Invoke(Main.instance, new object[] { true });
                }

                Main.hasFocus = true;
            }
            catch
            {
                // never let focus faking break the frame
            }
        }

        private void LogDebugTick(Player p)        {
            var head = NpcAt(_headIndex);
            var h0 = NpcAt(_handIndex0);
            var h1 = NpcAt(_handIndex1);
            RlLog.Info("dbg t=" + _ticksSinceReset +
                       " pos=(" + J.F(p.position.X) + "," + J.F(p.position.Y) + ")" +
                       " vel=(" + J.F(p.velocity.X) + "," + J.F(p.velocity.Y) + ")" +
                       " ground=" + Physics.OnSolidGround(p) +
                       " life=" + p.statLife + "/" + p.statLifeMax2 +
                       " ownHp=" + _hp +
                       " ctl=" + (p.controlLeft ? "L" : "-") + (p.controlRight ? "R" : "-") +
                       (p.controlJump ? "J" : "-") + (p.releaseJump ? "r" : "-") +
                       " move=" + _moveDir + " jumpPending=" + (_jumpPress ? 1 : 0) +
                       " immune=" + p.immuneTime +
                       " | head=" + PartBrief(head) +
                       " h0=" + PartBrief(h0) +
                       " h1=" + PartBrief(h1));
        }

        private static string PartBrief(NPC n)
        {
            if (n == null || !n.active)
            {
                return "none";
            }

            return "hp" + n.life + "/" + n.lifeMax + "@(" + J.F(n.Center.X) + "," + J.F(n.Center.Y) + ")";
        }

        private void HandleLine(string line)        {
            if (string.IsNullOrWhiteSpace(line))
            {
                return;
            }

            JObject o;
            try
            {
                o = JObject.Parse(line);
            }
            catch (Exception e)
            {
                RlLog.Warn("bad json from client: " + e.Message);
                return;
            }

            var cmd = (string)o["cmd"];
            if (cmd != "action")
            {
                RlLog.Info("cmd: " + cmd + " (ep=" + (o["ep"]?.ToString() ?? "-") + ")");
            }

            switch (cmd)
            {
                case "reset":
                    StartEpisode(o);
                    break;
                case "action":
                    ApplyAction(o);
                    break;
                case "ping":
                    _wire.Send("{\"type\":\"pong\",\"t\":" + (o["t"]?.ToString() ?? "0") + "}");
                    break;
                case "stop":
                    StopEpisode();
                    SendAck("stop");
                    break;
                case "shutdown":
                    StopEpisode();
                    SendAck("shutdown");
                    break;
                default:
                    RlLog.Warn("unknown command: " + cmd);
                    break;
            }
        }

        private void ApplyAction(JObject o)
        {
            if (_phase != SessionPhase.Running)
            {
                // Typically means the client has not read the terminal state yet
                // (the episode ended during the trainer's update pause). Re-send
                // the last state so it unblocks instead of timing out.
                if (_lastStateJson != null && Environment.TickCount64 - _lastIdleActionMs > 1000)
                {
                    _lastIdleActionMs = Environment.TickCount64;
                    RlLog.Warn("action received while idle; re-sending the last state");
                    _wire.Send(_lastStateJson);
                }

                return;
            }

            if (!(o["a"] is JArray arr) || arr.Count < 2)
            {
                return;
            }

            var move = arr[0].Value<int>();
            _moveDir = move < 0 ? -1 : (move > 0 ? 1 : 0);
            if (arr[1].Value<int>() != 0)
            {
                _jumpPress = true;
            }

            _awaitingAction = false;
        }

        public bool ConsumeJumpPress()
        {
            var j = _jumpPress;
            if (j)
            {
                _jumpPressedThisTick = true;
            }

            _jumpPress = false;
            return j;
        }

        /// <summary>
        /// Called at the end of every player update. The mod owns jumping
        /// completely (base jump + one air jump) instead of relying on vanilla's
        /// controlJump edge handling: one synthetic key press per decision was not
        /// reliably producing a vanilla jump, and owning it makes the physics
        /// deterministic for the learner.
        /// </summary>
        public void PostUpdatePlayer(Player p)
        {
            if (p == null)
            {
                return;
            }

            var grounded = Physics.OnSolidGround(p);
            if (grounded)
            {
                _extraJumpUsed = false;
            }

            // Keep the in-game health bar in sync with the HP value we own, so the
            // engine can never clamp the learner's life behind our back.
            if (_phase == SessionPhase.Running && !p.dead)
            {
                var display = _hp < 1 ? 1 : (_hp > Loadout.MaxLife ? Loadout.MaxLife : _hp);
                if (p.statLife != display)
                {
                    p.statLife = display;
                }
            }

            if (!_jumpPressedThisTick)
            {
                return;
            }

            if (grounded)
            {
                p.velocity.Y = Loadout.JumpVelocity;
            }
            else if (!_extraJumpUsed && p.velocity.Y > -1.5f)
            {
                p.velocity.Y = Loadout.ExtraJumpVelocity;
                _extraJumpUsed = true;
            }

            _jumpPressedThisTick = false;
        }

        // ---------------------------------------------------------------- episodes

        private void StartEpisode(JObject o)
        {
            if (!_worldReady)
            {
                SendLog("world not ready");
                return;
            }

            var p = Main.LocalPlayer;
            if (p == null || !p.active)
            {
                SendLog("no local player");
                return;
            }

            if (Main.netMode != NetmodeID.SinglePlayer)
            {
                SendLog("single player only (netMode=" + Main.netMode + ")");
                return;
            }

            if (!_arena.Built)
            {
                try
                {
                    _arena.Build();
                }
                catch (Exception e)
                {
                    RlLog.Error("arena build failed: " + e);
                    SendLog("arena build failed: " + e.Message);
                    return;
                }
            }

            if (!_arena.IsHealthy(out var why))
            {
                RlLog.Error("arena failed its health check (" + why + ") - repairing");
                _arena.Build();
                if (!_arena.IsHealthy(out why))
                {
                    RlLog.Error("arena is STILL unhealthy (" + why + ")");
                    SendLog("arena is not flat (" + why + "); the episode will be degenerate");
                }
            }

            _helloArenaBuilt = _arena.Built;
            _helloArenaCenter = _arena.CenterX;
            _helloArenaFloor = _arena.FloorY;

            _episode = IntOf(o, "ep", _episode + 1);
            _hpScale = ClampF(FloatOf(o, "hp_scale", 1f), 0.05f, 5f);
            _dmgScale = ClampF(FloatOf(o, "dmg_scale", 1f), 0.05f, 5f);
            _decisionTicks = ClampI(IntOf(o, "decision_ticks", DefaultDecisionTicks), 1, 20);
            _timeLimitTicks = ClampI(IntOf(o, "time_limit_ticks", DefaultTimeLimitTicks), 60, 200000);

            // The protocol counts time_limit_ticks in *decision* ticks; the game
            // loop counts in game ticks (60/s).
            _timeLimitGameTicks = (int)Math.Min(int.MaxValue - 1L, (long)_timeLimitTicks * _decisionTicks);

            TryDespawnEverything();

            if (p.dead || p.DeadOrGhost)
            {
                try
                {
                    p.Spawn(PlayerSpawnContext.ReviveFromDeath);
                }
                catch (Exception e)
                {
                    RlLog.Warn("revive failed: " + e.Message);
                }
            }

            _arena.PlacePlayer(p);
            Loadout.Apply(p);
            Loadout.Heal(p);
            p.immune = true;
            p.immuneTime = 60;
            p.immuneNoBlink = true;

            RlLog.Info("player placed: pos=(" + J.F(p.position.X) + "," + J.F(p.position.Y) + ")" +
                       " size=" + p.width + "x" + p.height +
                       " floorY=" + J.F(_arena.FloorY) +
                       " life=" + p.statLife + "/" + p.statLifeMax2 +
                       " base=" + p.statLifeMax);

            if (_debugEpisodesLeft > 0)
            {
                _debugEpisodesLeft--;
                _debugTicksLeft = 240;
                RlLog.Info("tick debug enabled for the first 240 ticks of this episode");
            }
            else
            {
                _debugTicksLeft = 0;
            }

            Main.dayTime = false;
            Main.time = 6000.0;
            Main.bloodMoon = false;
            Main.eclipse = false;
            Main.invasionType = 0;

            _moveDir = 0;
            _jumpPress = false;
            _jumpPressedThisTick = false;
            _extraJumpUsed = false;
            _ticksSinceReset = 0;
            _fireTimer = 0;
            _dmgDealt = 0;
            _dmgTaken = 0;
            _totalDealt = 0;
            _totalTaken = 0;
            _dmgTakenAccum = 0;
            _hp = Loadout.MaxLife;
            _endRequested = false;
            _endResult = null;
            _headIndex = -1;
            _handIndex0 = -1;
            _handIndex1 = -1;
            _waitTicks = 0;
            _oobTeleports = 0;
            _stepping = false;
            _awaitingAction = false;

            _phase = SessionPhase.Running;

            SpawnBoss(p);
            EnsureBossRefs();
            _prevBossHp = BossHpSum();
            _prevPlayerHp = p.statLife;

            SendAck("reset");
            RlLog.Info("episode " + _episode + " started (hpScale=" + J.F(_hpScale) +
                       ", dmgScale=" + J.F(_dmgScale) +
                       ", decisionTicks=" + _decisionTicks + ", limit=" + _timeLimitTicks +
                       "); waiting for the boss to assemble before the first observation");
        }

        private void SpawnBoss(Player p)
        {
            try
            {
                NPC.SpawnOnPlayer(p.whoAmI, NPCID.SkeletronHead);

                // SpawnOnPlayer places the head at an unpredictable spot (observed
                // 120 tiles sideways and deep underground). Move it to a fixed
                // point above the arena so the fight is reproducible; the hands are
                // created by the head's own AI relative to wherever it is.
                var target = new Vector2(_arena.CenterX, _arena.FloorY - 500f);
                EnsureBossRefs();
                var head = NpcAt(_headIndex);
                if (head != null)
                {
                    RlLog.Info("SkeletronHead spawned via NPC.SpawnOnPlayer at (" +
                               J.F(head.Center.X) + "," + J.F(head.Center.Y) + "), moving to (" +
                               J.F(target.X) + "," + J.F(target.Y) + ")");
                    head.position = target - new Vector2(head.width * 0.5f, head.height * 0.5f);
                    head.velocity = Vector2.Zero;
                    head.target = p.whoAmI;
                }
                else
                {
                    RlLog.Warn("SkeletronHead not found right after SpawnOnPlayer");
                }
            }
            catch (Exception e)
            {
                RlLog.Error("boss spawn failed: " + e);
                SendLog("boss spawn failed: " + e.Message);
            }
        }

        private void EndEpisode()
        {
            var result = _endResult ?? "timeout";
            EmitState(true, result);
            EmitEpisodeEnd(result);
            TryDespawnEverything();
            _phase = SessionPhase.Idle;
            _endRequested = false;
            _endResult = null;
            _moveDir = 0;
            _jumpPress = false;
            _stepping = false;
            _awaitingAction = false;
            RlLog.Info("episode " + _episode + " ended: " + result + " after " + _ticksSinceReset + " ticks");
        }

        private void StopEpisode()
        {
            TryDespawnEverything();
            _phase = SessionPhase.Idle;
            _moveDir = 0;
            _jumpPress = false;
            _stepping = false;
            _awaitingAction = false;
            RlLog.Info("episode " + _episode + " stopped by client");
        }

        private void AbortToIdle(string reason)
        {
            RlLog.Warn("aborting episode: " + reason);
            try
            {
                TryDespawnEverything();
            }
            catch (Exception e)
            {
                RlLog.Error("abort cleanup: " + e.Message);
            }

            _phase = SessionPhase.Idle;
            _moveDir = 0;
            _jumpPress = false;
            _stepping = false;
            _awaitingAction = false;
            _endRequested = false;
            _endResult = null;
        }

        private void RequestEnd(string result)
        {
            if (_endRequested)
            {
                return;
            }

            _endRequested = true;
            _endResult = result;
        }

        // ---------------------------------------------------------------- boss / world

        public void OnNpcSpawn(NPC npc)
        {
            if (npc == null || _phase != SessionPhase.Running)
            {
                return;
            }

            if (npc.type != NPCID.SkeletronHead && npc.type != NPCID.SkeletronHand)
            {
                return;
            }

            if (Math.Abs(_hpScale - 1f) > 0.001f)
            {
                npc.lifeMax = Math.Max(1, (int)(npc.lifeMax * _hpScale));
                npc.life = npc.lifeMax;
            }

            RlLog.Info("boss part spawned: type=" + npc.type + " lifeMax=" + npc.lifeMax + " hpScale=" + J.F(_hpScale));
        }

        public void OnNpcKilled(NPC npc)
        {
            if (npc == null || _phase != SessionPhase.Running)
            {
                return;
            }

            if (npc.type == NPCID.SkeletronHead)
            {
                RequestEnd("win");
            }
        }

        private void EnsureBossRefs()
        {
            _headIndex = -1;
            _handIndex0 = -1;
            _handIndex1 = -1;

            for (var i = 0; i < Main.maxNPCs; i++)
            {
                var n = Main.npc[i];
                if (n == null || !n.active)
                {
                    continue;
                }

                if (n.type == NPCID.SkeletronHead)
                {
                    if (_headIndex < 0)
                    {
                        _headIndex = i;
                    }
                }
                else if (n.type == NPCID.SkeletronHand)
                {
                    if (_handIndex0 < 0)
                    {
                        _handIndex0 = i;
                    }
                    else if (_handIndex1 < 0)
                    {
                        _handIndex1 = i;
                    }
                }
            }
        }

        private void TryDespawnEverything()
        {
            try
            {
                for (var i = 0; i < Main.maxNPCs; i++)
                {
                    var n = Main.npc[i];
                    if (n == null || !n.active)
                    {
                        continue;
                    }

                    if (n.type == NPCID.SkeletronHead || n.type == NPCID.SkeletronHand)
                    {
                        n.active = false;
                        continue;
                    }

                    if (!n.friendly && !n.townNPC)
                    {
                        n.active = false;
                    }
                }

                for (var i = 0; i < Main.maxProjectiles; i++)
                {
                    var pr = Main.projectile[i];
                    if (pr != null && pr.active)
                    {
                        pr.active = false;
                    }
                }
            }
            catch (Exception e)
            {
                RlLog.Error("despawn: " + e.Message);
            }
        }

        private int BossHpSum()
        {
            var sum = 0;
            var head = NpcAt(_headIndex);
            if (Alive(head))
            {
                sum += head.life;
            }

            var h0 = NpcAt(_handIndex0);
            if (Alive(h0))
            {
                sum += h0.life;
            }

            var h1 = NpcAt(_handIndex1);
            if (Alive(h1))
            {
                sum += h1.life;
            }

            return sum;
        }

        private bool BossAlive()
        {
            return Alive(NpcAt(_headIndex)) || Alive(NpcAt(_handIndex0)) || Alive(NpcAt(_handIndex1));
        }

        /// <summary>Sum of lifeMax over every boss part that currently exists.</summary>
        private int BossMaxHpSum()
        {
            var sum = 0;
            var head = NpcAt(_headIndex);
            if (head != null)
            {
                sum += head.lifeMax;
            }

            var h0 = NpcAt(_handIndex0);
            if (h0 != null)
            {
                sum += h0.lifeMax;
            }

            var h1 = NpcAt(_handIndex1);
            if (h1 != null)
            {
                sum += h1.lifeMax;
            }

            return sum;
        }

        private NPC NpcAt(int index)
        {
            if (index < 0 || index >= Main.maxNPCs)
            {
                return null;
            }

            var n = Main.npc[index];
            return n != null && n.active ? n : null;
        }

        private static bool Alive(NPC n) => n != null && n.active && n.life > 0;

        // ---------------------------------------------------------------- combat

        private void FireTick(Player p)
        {
            _fireTimer++;
            if (_fireTimer < ArrowInterval)
            {
                return;
            }

            _fireTimer = 0;

            var target = PickTarget();
            if (target == null)
            {
                return;
            }

            var from = p.Center;
            var to = target.Center;
            var dist = Vector2.Distance(from, to);
            if (dist < 1f)
            {
                return;
            }

            // Light target leading: arrows are slow relative to a charging boss.
            var lead = dist / ArrowSpeed * 0.9f;
            to += target.velocity * lead;

            var dir = to - from;
            if (dir.LengthSquared() < 1f)
            {
                return;
            }

            dir.Normalize();

            var dmg = Math.Max(1, (int)p.GetTotalDamage(DamageClass.Ranged).ApplyTo(Loadout.ArrowDamageForDifficulty()));
            var source = new EntitySource_Parent(p, "TerrariaRLBridge");
            var idx = Projectile.NewProjectile(source, from, dir * ArrowSpeed, ProjectileID.FireArrow, dmg, 2f, p.whoAmI);
            if (idx >= 0 && idx < Main.maxProjectiles)
            {
                var pr = Main.projectile[idx];
                pr.friendly = true;
                pr.hostile = false;
            }
        }

        private NPC PickTarget()
        {
            var h0 = NpcAt(_handIndex0);
            if (Alive(h0))
            {
                return h0;
            }

            var h1 = NpcAt(_handIndex1);
            if (Alive(h1))
            {
                return h1;
            }

            var head = NpcAt(_headIndex);
            return Alive(head) ? head : null;
        }

        private void TrackDamage(Player p)
        {
            var hp = (float)BossHpSum();
            if (hp < _prevBossHp)
            {
                var d = _prevBossHp - hp;
                _dmgDealt += d;
                _totalDealt += d;
            }

            _prevBossHp = hp;

            if (_dmgTakenAccum > 0)
            {
                _dmgTaken += _dmgTakenAccum;
                _totalTaken += _dmgTakenAccum;
                _dmgTakenAccum = 0;
            }

            _prevPlayerHp = p.statLife;
        }

        // ---------------------------------------------------------------- wire output

        /// <summary>
        /// Handshake. Runs on the network accept thread so a paused / not-drawing
        /// game can never delay or swallow it; only cached primitive data is read.
        /// </summary>
        private void SendHelloFromNetworkThread()
        {
            var sb = new StringBuilder(320);
            sb.Append("{\"type\":\"hello\",");
            J.AppendString(sb, "mod", "TerrariaRLBridge");
            sb.Append(',');
            J.AppendString(sb, "version", Version);
            sb.Append(',');
            J.AppendString(sb, "world", _helloWorld);
            sb.Append(',');
            J.AppendString(sb, "player", _helloPlayer);
            sb.Append(',');
            J.AppendInt(sb, "decision_ticks", _decisionTicks);
            sb.Append(',');
            J.AppendInt(sb, "tickrate", 60);
            sb.Append(',');
            sb.Append("\"arena\":");
            if (_helloArenaBuilt)
            {
                sb.Append("{\"center_x\":").Append(J.F(_helloArenaCenter))
                    .Append(",\"floor_y\":").Append(J.F(_helloArenaFloor)).Append('}');
            }
            else
            {
                sb.Append("null");
            }

            sb.Append('}');
            _wire.Send(sb.ToString());
            RlLog.Info("hello sent");
        }

        private void SendAck(string cmd)
        {
            _sb.Clear();
            _sb.Append("{\"type\":\"ack\",");
            J.AppendString(_sb, "cmd", cmd);
            _sb.Append(',');
            J.AppendInt(_sb, "ep", _episode);
            _sb.Append('}');
            _wire.Send(_sb.ToString());
        }

        private void SendLog(string msg)
        {
            _sb.Clear();
            _sb.Append("{\"type\":\"log\",");
            J.AppendString(_sb, "level", "info");
            _sb.Append(',');
            J.AppendString(_sb, "msg", msg);
            _sb.Append('}');
            _wire.Send(_sb.ToString());
            RlLog.Info("to client: " + msg);
        }

        private void EmitState(bool done, string result)
        {
            var p = Main.LocalPlayer;
            if (p == null)
            {
                return;
            }

            _sb.Clear();
            _sb.Append("{\"type\":\"state\",");
            J.AppendInt(_sb, "ep", _episode);
            _sb.Append(',');
            J.AppendInt(_sb, "tick", _ticksSinceReset / Math.Max(1, _decisionTicks));
            _sb.Append(',');
            J.AppendBool(_sb, "done", done);
            _sb.Append(',');
            _sb.Append("\"result\":").Append(result == null ? "null" : "\"" + J.Esc(result) + "\"").Append(',');

            _sb.Append("\"player\":{");
            J.AppendFloat(_sb, "x", p.Center.X);
            _sb.Append(',');
            J.AppendFloat(_sb, "y", p.Center.Y);
            _sb.Append(',');
            J.AppendFloat(_sb, "vx", p.velocity.X);
            _sb.Append(',');
            J.AppendFloat(_sb, "vy", p.velocity.Y);
            _sb.Append(',');
            J.AppendInt(_sb, "hp", Math.Max(0, Math.Min(Loadout.MaxLife, _hp)));
            _sb.Append(',');
            J.AppendInt(_sb, "maxhp", Loadout.MaxLife);
            _sb.Append(',');
            J.AppendBool(_sb, "onGround", IsGrounded(p));
            _sb.Append(',');
            J.AppendInt(_sb, "jumps_left", ExtraJumpsLeft(p));
            _sb.Append(',');
            J.AppendBool(_sb, "dead", p.dead || p.DeadOrGhost);
            _sb.Append('}').Append(',');

            _sb.Append("\"boss\":{");
            J.AppendBool(_sb, "active", BossAlive());
            _sb.Append(',');
            _sb.Append("\"head\":");
            AppendPartBody(_sb, NpcAt(_headIndex));
            _sb.Append(',');
            _sb.Append("\"hands\":[");
            AppendPartBody(_sb, NpcAt(_handIndex0));
            _sb.Append(',');
            AppendPartBody(_sb, NpcAt(_handIndex1));
            _sb.Append("]},");

            J.AppendFloat(_sb, "dmg_dealt", (float)_dmgDealt);
            _sb.Append(',');
            J.AppendFloat(_sb, "dmg_taken", (float)_dmgTaken);
            _sb.Append(',');

            AppendProjectiles(_sb, p);
            _sb.Append(',');

            _sb.Append("\"arena\":{");
            J.AppendFloat(_sb, "center_x", _arena.CenterX);
            _sb.Append(',');
            J.AppendFloat(_sb, "floor_y", _arena.FloorY);
            _sb.Append("}}");

            var json = _sb.ToString();
            _lastStateJson = json;
            _lastEmitMs = Environment.TickCount64;
            _wire.Send(json);

            _dmgDealt = 0;
            _dmgTaken = 0;
        }

        private static void AppendPartBody(StringBuilder sb, NPC n)
        {
            if (n == null || !n.active)
            {
                sb.Append("{\"x\":0,\"y\":0,\"vx\":0,\"vy\":0,\"hp\":0,\"maxhp\":0,\"alive\":false}");
                return;
            }

            sb.Append('{');
            J.AppendFloat(sb, "x", n.Center.X);
            sb.Append(',');
            J.AppendFloat(sb, "y", n.Center.Y);
            sb.Append(',');
            J.AppendFloat(sb, "vx", n.velocity.X);
            sb.Append(',');
            J.AppendFloat(sb, "vy", n.velocity.Y);
            sb.Append(',');
            J.AppendInt(sb, "hp", n.life);
            sb.Append(',');
            J.AppendInt(sb, "maxhp", Math.Max(1, n.lifeMax));
            sb.Append(',');
            J.AppendBool(sb, "alive", n.active && n.life > 0);
            sb.Append('}');
        }

        private void AppendProjectiles(StringBuilder sb, Player p)
        {
            sb.Append("\"proj\":[");

            var center = p.Center;
            const float maxDistSq = 1200f * 1200f;
            var count = 0;

            for (var i = 0; i < Main.maxProjectiles; i++)
            {
                var pr = Main.projectile[i];
                if (pr == null || !pr.active || !pr.hostile)
                {
                    continue;
                }

                var d = Vector2.DistanceSquared(pr.Center, center);
                if (d > maxDistSq)
                {
                    continue;
                }

                if (count < 16)
                {
                    ProjIdx[count] = i;
                    ProjDist[count] = d;
                    count++;
                }
                else
                {
                    var worst = 0;
                    for (var k = 1; k < 16; k++)
                    {
                        if (ProjDist[k] > ProjDist[worst])
                        {
                            worst = k;
                        }
                    }

                    if (d < ProjDist[worst])
                    {
                        ProjIdx[worst] = i;
                        ProjDist[worst] = d;
                    }
                }
            }

            // insertion sort (n <= 16)
            for (var i = 1; i < count; i++)
            {
                var idx = ProjIdx[i];
                var dist = ProjDist[i];
                var j = i - 1;
                while (j >= 0 && ProjDist[j] > dist)
                {
                    ProjIdx[j + 1] = ProjIdx[j];
                    ProjDist[j + 1] = ProjDist[j];
                    j--;
                }

                ProjIdx[j + 1] = idx;
                ProjDist[j + 1] = dist;
            }

            for (var i = 0; i < count; i++)
            {
                if (i > 0)
                {
                    sb.Append(',');
                }

                var pr = Main.projectile[ProjIdx[i]];
                sb.Append('{');
                J.AppendFloat(sb, "x", pr.Center.X);
                sb.Append(',');
                J.AppendFloat(sb, "y", pr.Center.Y);
                sb.Append(',');
                J.AppendFloat(sb, "vx", pr.velocity.X);
                sb.Append(',');
                J.AppendFloat(sb, "vy", pr.velocity.Y);
                sb.Append(',');
                J.AppendInt(sb, "kind", 1);
                sb.Append('}');
            }

            sb.Append(']');
        }

        private void EmitEpisodeEnd(string result)
        {
            _sb.Clear();
            _sb.Append("{\"type\":\"episode_end\",");
            J.AppendInt(_sb, "ep", _episode);
            _sb.Append(',');
            J.AppendString(_sb, "result", result);
            _sb.Append(',');
            J.AppendInt(_sb, "ticks", _ticksSinceReset);
            _sb.Append(',');
            J.AppendFloat(_sb, "dealt", (float)_totalDealt);
            _sb.Append(',');
            J.AppendFloat(_sb, "taken", (float)_totalTaken);
            _sb.Append(',');
            var p = Main.LocalPlayer;
            J.AppendInt(_sb, "player_hp", p != null ? p.statLife : 0);
            _sb.Append('}');
            _wire.Send(_sb.ToString());
        }

        // ---------------------------------------------------------------- helpers

        private static bool IsGrounded(Player p)
        {
            return !p.dead && Physics.OnSolidGround(p);
        }

        private int ExtraJumpsLeft(Player p)
        {
            if (Physics.OnSolidGround(p))
            {
                return 1;
            }

            return _extraJumpUsed ? 0 : 1;
        }

        private static string SafeWorldName()
        {
            try
            {
                return Main.worldName ?? string.Empty;
            }
            catch
            {
                return string.Empty;
            }
        }

        private static string SafePlayerName()
        {
            try
            {
                var p = Main.LocalPlayer;
                return p?.name ?? string.Empty;
            }
            catch
            {
                return string.Empty;
            }
        }

        private static int IntOf(JObject o, string key, int def)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null)
            {
                return def;
            }

            try
            {
                return t.Value<int>();
            }
            catch
            {
                return def;
            }
        }

        private static float FloatOf(JObject o, string key, float def)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null)
            {
                return def;
            }

            try
            {
                return t.Value<float>();
            }
            catch
            {
                return def;
            }
        }

        private static int ClampI(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
        private static float ClampF(float v, float lo, float hi) => v < lo ? lo : (v > hi ? hi : v);
    }
}
