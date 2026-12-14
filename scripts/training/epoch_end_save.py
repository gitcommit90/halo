"""Save a checkpoint at every epoch end and every args.save_steps optimizer steps.

HF Trainer accepts only one save_strategy. The v8 recipe uses save_strategy "steps" and this callback asks for a save
at each epoch end as well, so the epoch-1 and epoch-2 checkpoints exist exactly as with save_strategy "epoch".
On resume, HF Trainer keeps the save interval stored in the checkpoint's trainer_state.json, not the recipe's; this
callback also requests a save whenever global_step is a multiple of args.save_steps (the recipe value), so a changed
interval takes effect after a resume. It changes only when the trainer saves; it never touches the model, optimizer,
data order or loss.
"""
from transformers import TrainerCallback


class EpochEndSave(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        n = int(getattr(args, "save_steps", 0) or 0)
        if n > 0 and state.global_step > 0 and state.global_step % n == 0:
            control.should_save = True
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = True
        return control
