from typing import Any, Callable, Dict, List, Optional, Union

import math
import torch
from diffusers.utils.torch_utils import randn_tensor

from model.pipeline import retrieve_timesteps


def _as_batch_angle(value, sample: torch.FloatTensor) -> torch.FloatTensor:
    batch_shape = (sample.shape[0], *([1] * (sample.ndim - 1)))
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=sample.device, dtype=torch.float32)
    value = value.to(device=sample.device, dtype=torch.float32)
    if value.ndim == 0:
        value = value.expand(sample.shape[0])
    return value.reshape(batch_shape)


def scm_flux_transformer_forward(
    transformer,
    latents: torch.FloatTensor,
    angle: torch.FloatTensor,
    sigma_data: float,
    guidance: Optional[torch.FloatTensor],
    prompt_embeds: torch.FloatTensor,
    pooled_prompt_embeds: torch.FloatTensor,
    text_ids: torch.FloatTensor,
    image_ids: torch.FloatTensor,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
):
    batch_size = latents.shape[0]
    angle = angle.to(device=latents.device, dtype=torch.float32)
    if angle.ndim == 0:
        angle = angle.expand(batch_size)

    timestep = angle.to(latents.dtype)
    latents_model_input = latents / sigma_data
    scm_timestep = torch.sin(timestep) / (torch.cos(timestep) + torch.sin(timestep))
    scm_timestep_expanded = scm_timestep.view(-1, *([1] * (latents.ndim - 1)))
    input_scale = torch.sqrt(scm_timestep_expanded.square() + (1 - scm_timestep_expanded).square())
    latent_model_input = latents_model_input * input_scale

    if text_ids.ndim == 3:
        text_ids = text_ids[0]
    if image_ids.ndim == 3:
        image_ids = image_ids[0]

    raw_output = transformer(
        hidden_states=latent_model_input,
        timestep=scm_timestep,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        joint_attention_kwargs=joint_attention_kwargs,
        return_dict=False,
    )[0]

    model_output = (
        (1 - 2 * scm_timestep_expanded) * latent_model_input
        + (1 - 2 * scm_timestep_expanded + 2 * scm_timestep_expanded.square()) * raw_output
    ) / input_scale
    return model_output.float() * sigma_data


def scm_step_with_logprob(
    model_output: torch.FloatTensor,
    sample: torch.FloatTensor,
    angle: Union[float, torch.FloatTensor],
    next_angle: Union[float, torch.FloatTensor],
    sigma_data: float = 0.5,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
):
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    angle = _as_batch_angle(angle, sample)
    next_angle = _as_batch_angle(next_angle, sample)
    if not torch.all((angle >= next_angle) & (next_angle >= 0) & (angle <= math.pi / 2 + 1e-4)):
        raise ValueError("SCM expects angle timesteps pi/2 >= current >= next >= 0")

    pred_x0 = torch.cos(angle) * sample - torch.sin(angle) * model_output
    prev_sample_mean = torch.cos(next_angle) * pred_x0
    step_std = float(sigma_data) * torch.sin(next_angle)

    if torch.any(step_std <= 0):
        if prev_sample is None and torch.all(step_std == 0):
            prev_sample = prev_sample_mean
            log_prob = torch.zeros(sample.shape[0], device=sample.device, dtype=torch.float32)
            return prev_sample, log_prob, prev_sample_mean, step_std, pred_x0
        raise ValueError("SCM deterministic final step has zero variance and should not be optimized")

    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + step_std * variance_noise

    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * step_std.square())
        - torch.log(step_std)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, step_std, pred_x0


def scm_compute_log_prob(
    transformer,
    sample,
    step_index: int,
    guidance_scale: float,
    sigma_data: float = 0.5,
):
    latents = sample["latents"][:, step_index]
    batch_size = latents.shape[0]
    angle = sample["angles"][:, step_index]
    next_angle = sample["next_angles"][:, step_index]
    device = latents.device
    dtype = latents.dtype

    transformer_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    if transformer_config.guidance_embeds:
        guidance = torch.full([batch_size], guidance_scale, device=device, dtype=torch.float32).to(dtype)
    else:
        guidance = None

    model_output = scm_flux_transformer_forward(
        transformer,
        latents,
        angle,
        sigma_data,
        guidance,
        sample["prompt_embeds"],
        sample["pooled_prompt_embeds"],
        sample["text_ids"],
        sample["image_ids"],
    )
    return scm_step_with_logprob(
        model_output,
        latents,
        angle,
        next_angle,
        sigma_data=sigma_data,
        prev_sample=sample["next_latents"][:, step_index],
    )


@torch.no_grad()
def scm_pipeline_with_logprob(
    self,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    eta: float = 0.0,
    num_inference_steps: int = 4,
    timesteps: List[int] = None,
    max_timesteps: float = 1.57080,
    intermediate_timesteps: float = 1.3,
    guidance_scale: float = 3.5,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 256,
):
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor

    self.check_inputs(
        prompt,
        prompt_2,
        height,
        width,
        num_inference_steps=num_inference_steps,
        timesteps=timesteps,
        max_timesteps=max_timesteps,
        intermediate_timesteps=intermediate_timesteps,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        max_sequence_length=max_sequence_length,
    )

    self._guidance_scale = guidance_scale
    self._joint_attention_kwargs = joint_attention_kwargs
    self._interrupt = False

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device
    lora_scale = self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
    prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        lora_scale=lora_scale,
    )

    num_channels_latents = self.transformer.config.in_channels // 4
    latents, latent_image_ids = self.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )
    sigma_data = float(self.scheduler.config.sigma_data)
    latents = latents * sigma_data

    angle_grid, num_inference_steps = retrieve_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        timesteps,
        sigmas=None,
        max_timesteps=max_timesteps,
        intermediate_timesteps=intermediate_timesteps,
    )
    if hasattr(self.scheduler, "set_begin_index"):
        self.scheduler.set_begin_index(0)

    guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
    guidance = guidance.expand(latents.shape[0]).to(prompt_embeds.dtype)

    current_angles = angle_grid[:-1].to(device=device, dtype=torch.float32)
    next_angles = angle_grid[1:].to(device=device, dtype=torch.float32)
    self._num_timesteps = len(current_angles)

    all_latents = [latents]
    all_log_probs = []
    pred_x0 = None
    with self.progress_bar(total=len(current_angles)) as progress_bar:
        for step_index, angle in enumerate(current_angles):
            if self.interrupt:
                continue

            next_angle = next_angles[step_index]
            latents_dtype = latents.dtype
            model_output = scm_flux_transformer_forward(
                self.transformer,
                latents,
                angle,
                sigma_data,
                guidance,
                prompt_embeds,
                pooled_prompt_embeds,
                text_ids,
                latent_image_ids,
                self.joint_attention_kwargs,
            )
            latents, log_prob, _, _, pred_x0 = scm_step_with_logprob(
                model_output,
                latents,
                angle,
                next_angle,
                sigma_data=sigma_data,
                generator=generator,
            )
            if latents.dtype != latents_dtype:
                latents = latents.to(latents_dtype)
            all_latents.append(latents)
            all_log_probs.append(log_prob)

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for key in callback_on_step_end_tensor_inputs:
                    callback_kwargs[key] = locals()[key]
                callback_outputs = callback_on_step_end(self, step_index, angle, callback_kwargs)
                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

            progress_bar.update()

    if pred_x0 is None:
        pred_x0 = latents
    decode_latents = pred_x0 / sigma_data
    if output_type == "latent":
        image = decode_latents
    else:
        decode_latents = self._unpack_latents(decode_latents, height, width, self.vae_scale_factor)
        decode_latents = (decode_latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        decode_latents = decode_latents.to(dtype=self.vae.dtype)
        image = self.vae.decode(decode_latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)

    step_stds = sigma_data * torch.sin(next_angles)
    scm_times = {
        "angles": current_angles,
        "next_angles": next_angles,
        "stds": step_stds,
        "stochastic_mask": step_stds > 0,
        "angle_grid": angle_grid.to(device=device, dtype=torch.float32),
        "sigma_data": torch.tensor(sigma_data, device=device, dtype=torch.float32),
    }
    self.maybe_free_model_hooks()
    return image, all_latents, latent_image_ids, text_ids, all_log_probs, scm_times
