using System;
using Terraria;
using Terraria.ModLoader;
using TerrariaRLBridge.Bridge;

namespace TerrariaRLBridge
{
    /// <summary>
    /// Drives the player from the policy's latent action. Only active while an
    /// episode is running; when idle the vanilla keyboard input is untouched.
    /// </summary>
    public class BridgePlayer : ModPlayer
    {
        public override void ResetEffects()
        {
            // Runs every tick before the derived stats are computed. statLifeMax is
            // derived from ConsumedLifeCrystals by the engine, so pin that input.
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.StatBonusActive)
            {
                return;
            }

            Loadout.SetMaxLifeInputs(Player);
        }

        public override void SetControls()
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ControlActive)
            {
                return;
            }

            if (Player.whoAmI != Main.myPlayer)
            {
                return;
            }

            // Always consume the queued press so the flag cannot leak into a
            // later tick; PostUpdatePlayer turns it into an actual jump.
            s.ConsumeJumpPress();
            var move = s.MoveDir;

            Player.controlLeft = move < 0;
            Player.controlRight = move > 0;
            // Jumping is implemented by the mod (see RlSession.PostUpdatePlayer),
            // so the vanilla jump input stays off.
            Player.controlJump = false;
            Player.controlUp = false;
            Player.controlDown = false;
            Player.controlUseItem = false;
            Player.controlUseTile = false;
            Player.controlQuickMana = false;
            Player.controlMount = false;
        }

        public override void ModifyHurt(ref Player.HurtModifiers modifiers)
        {
            // Incoming damage curriculum: Master mode hits so hard that an untrained
            // policy dies before it can learn anything, so the trainer ramps this
            // from a fraction up to 1.0.
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ControlActive)
            {
                return;
            }

            var scale = s.DamageScale;
            if (Math.Abs(scale - 1f) > 0.001f)
            {
                modifiers.FinalDamage = modifiers.FinalDamage.Scale(scale);
            }
        }

        public override void OnHurt(Player.HurtInfo info)
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || Player.whoAmI != Main.myPlayer)
            {
                return;
            }

            s.OnPlayerHurt(info.Damage);
        }

        public override void PostUpdateRunSpeeds()
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ControlActive || Player.whoAmI != Main.myPlayer)
            {
                return;
            }

            // These values are recomputed from scratch every tick, so applying a
            // constant multiplier here is safe (and equals Hermes-boots mobility).
            Player.maxRunSpeed *= Loadout.SpeedMultiplier;
            Player.accRunSpeed *= Loadout.SpeedMultiplier;
            Player.runAcceleration *= Loadout.SpeedMultiplier;
            Player.runSlowdown *= Loadout.SpeedMultiplier;
        }

        public override void PostUpdate()
        {
            var s = BridgeMod.Instance?.Session;
            if (s == null || !s.ControlActive || Player.whoAmI != Main.myPlayer)
            {
                return;
            }

            s.PostUpdatePlayer(Player);
        }
    }
}
