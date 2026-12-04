"""Dataset contract for paired image super resolution."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class SRDatasetRef(BaseModel):
    """One split containing matching ``LR/<id>.npy`` and ``HR/<id>.npy`` files.

    Shapes exclude the channel dimension. Images on disk may be ``(H, W)`` for
    a single channel or ``(C, H, W)``; the loader always returns ``(C, H, W)``.
    The SR models are x2 and single channel, so only ``scale_factor=2`` and
    ``channels=1`` are accepted.
    """

    root: str = Field(description="Split directory containing LR/ and HR/.")
    lr_shape: tuple[int, int] = Field(description="Low resolution (height, width).")
    hr_shape: tuple[int, int] = Field(description="High resolution (height, width).")
    scale_factor: int = Field(description="Integer enlargement in each axis; must be 2.")
    channels: int = Field(default=1, description="Image channels; must be 1.")
    num_samples: int | None = Field(default=None, ge=1)

    @field_validator("scale_factor")
    @classmethod
    def check_scale_factor(cls, value: int) -> int:
        if value != 2:
            raise ValueError(f"scale_factor must be 2 (the SR models are x2), got {value}")
        return value

    @field_validator("channels")
    @classmethod
    def check_channels(cls, value: int) -> int:
        if value != 1:
            raise ValueError(f"channels must be 1 (the SR models are single channel), got {value}")
        return value

    @model_validator(mode="after")
    def check_shapes(self) -> SRDatasetRef:
        if any(dim < 1 for dim in (*self.lr_shape, *self.hr_shape)):
            raise ValueError("LR and HR dimensions must be positive")
        expected = tuple(dim * self.scale_factor for dim in self.lr_shape)
        if self.hr_shape != expected:
            raise ValueError(
                f"HR shape {self.hr_shape} must be {expected} for scale factor "
                f"{self.scale_factor}"
            )
        return self
