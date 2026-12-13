"""Result residency, stream handoff and explicit xarray conversion."""

from collections.abc import Iterator, Mapping
from typing import Any


class RadialResult(Mapping[str, Any]):
    """A result mapping owning the buffers needed by asynchronous CUDA work."""

    def __init__(self, data, *, event=None, owner=None):
        self._data = data
        self._event = event
        self._owner = owner

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def wait_on(self, stream) -> None:
        """Make a consumer CUDA stream wait for this result."""
        if self._event is not None:
            stream.wait_event(self._event)

    def to_host(self) -> "RadialResult":
        """Synchronize if needed and copy only returned device arrays."""
        if self._event is None:
            return self
        self._event.synchronize()
        data = {key: value.get() if hasattr(value, "__cuda_array_interface__") else value
                for key, value in self.items()}
        data["metadata"] = {**data["metadata"], "result_residency": "host",
                            "output_device_to_host_bytes": sum(value.nbytes for value in self.values()
                                                               if hasattr(value, "__cuda_array_interface__"))}
        return RadialResult(data)

    def to_xarray(self):
        """Return an xarray Dataset, transferring output explicitly if needed."""
        import xarray as xr

        source = self.to_host()
        coords = {key: list(source[key]) if key == "case_ids" else source[key]
                  for key in ("case_ids", "energy_eV", "q_nm_inv")}
        if "chi_deg" in source:
            coords["chi_deg"] = source["chi_deg"]
        dims = ("case_ids", "energy_eV", "q_nm_inv")
        fields = {name: (dims, source[name]) for name in
                  ("I_para", "I_perp", "I", "A", "A_valid", "q_supported", "p", "s") if name in source}
        if "I_chi" in source:
            fields["I_chi"] = ((*dims, "chi_deg"), source["I_chi"])
        for name in ("hermite_t", "hermite_chord_norm", "hermite_residual_ratio", "hermite_flags"):
            if name in source:
                fields[name] = (dims[:2], source[name])
        return xr.Dataset(fields, coords=coords, attrs=source["metadata"])
