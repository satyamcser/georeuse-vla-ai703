"""Opt-in, process-local observation of the pinned cache's actual write contracts."""

from __future__ import annotations

import functools
import inspect
from contextlib import contextmanager

from georeuse.experiments.cache_slot_provenance import CacheSlotLedger, LayerLayout


def cache_layouts(cache):
    if len(cache.key_cache) != len(cache.value_cache):
        raise ValueError("Unequal key/value layer counts")
    result = []
    for key, value in zip(cache.key_cache, cache.value_cache, strict=True):
        if not hasattr(key, "shape") or not hasattr(value, "shape"):
            raise ValueError("Empty/skipped layer is unsupported in this diagnostic")
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape or key.shape[0] != 1:
            raise ValueError("Diagnostic requires matching batch-one rank-four KV")
        result.append(LayerLayout(
            key.shape[2], (key.shape[0], key.shape[1], key.shape[3]),
            (value.shape[0], value.shape[1], value.shape[3]), str(key.dtype), str(value.dtype),
        ))
    return tuple(result)


class CacheSlotObserver:
    """No-op outside explicit query scopes; no cache tensors are written here.

    The caller must pin the loaded cache/decoder sources and install only in its
    own diagnostic process. Strong tensor references prove reconstruction aliases;
    a pointer or cache object identity alone does not.
    """

    def __init__(self, cache_class, decoder_layers):
        self.cache_class = cache_class
        self.decoder_layers = tuple(decoder_layers)
        self.ledger = CacheSlotLedger()
        self.active = False
        self.events = []
        self.frames = {}
        self._pairs = ()
        self._decoder_stack = []
        self._reconstruction_depth = 0
        self._installed = False
        self._restore = []

    def begin_query(self, episode, query, *, frames=None, reset=False):
        if self.active:
            raise ValueError("Observer query cannot be nested")
        if reset:
            self.ledger.reset(episode)
            self._pairs = ()
        elif episode != self.ledger.episode:
            raise ValueError("Episode changed without explicit reset")
        self.ledger.begin_query(query)
        self.frames = dict(frames or {})
        self.events = []
        self.active = True

    def finish_query(self, *, succeeded):
        if not self.active:
            raise ValueError("Observer query is not active")
        try:
            self.ledger.finish_query(succeeded=succeeded)
        finally:
            self.active = False
            self.frames = {}

    def _remember(self, cache):
        self._pairs = tuple(zip(cache.key_cache, cache.value_cache, strict=True))

    def _aliases(self, cache):
        pairs = tuple(zip(cache.key_cache, cache.value_cache, strict=True))
        return len(pairs) == len(self._pairs) and all(
            key is old_key and value is old_value
            for (key, value), (old_key, old_value) in zip(pairs, self._pairs, strict=True)
        )

    def _unknown(self, cache, reason):
        self.events.append({"kind": "unknown", "reason": reason})
        try:
            self.ledger.observe_reconstruction(cache_layouts(cache), verified_alias=False)
            self._remember(cache)
        except (ValueError, TypeError, AttributeError):
            pass
        self.ledger.invalidate(reason)

    def install(self):
        if self._installed:
            raise ValueError("Observer is already installed")
        cls = self.cache_class
        names = ("update", "crop", "from_legacy_cache")
        if any(getattr(getattr(cls, name), "_georeuse_slot_observer", False) for name in names):
            raise ValueError("A cache observer is already installed")
        originals = {name: cls.__dict__[name] for name in names}
        forwards = [(layer, "forward" in vars(layer), layer.forward,
                     inspect.signature(layer.forward)) for layer in self.decoder_layers]
        observer = self

        @functools.wraps(originals["update"])
        def update(cache, key_states, value_states, layer_idx, cache_kwargs=None):
            if not observer.active or observer._reconstruction_depth:
                return originals["update"](
                    cache, key_states, value_states, layer_idx, cache_kwargs,
                )
            associated = observer._aliases(cache)
            before = (cache.key_cache[layer_idx].shape[2]
                      if len(cache.key_cache) > layer_idx
                      and hasattr(cache.key_cache[layer_idx], "shape") else 0)
            result = originals["update"](cache, key_states, value_states, layer_idx, cache_kwargs)
            try:
                if not associated:
                    observer._unknown(cache, "decoder received an unassociated cache")
                context = observer._decoder_stack[-1] if observer._decoder_stack else None
                if context is None or context[0] != layer_idx or context[1] is not cache:
                    observer._unknown(cache, "cache update outside verified decoder context")
                    return result
                layouts = cache_layouts(cache)
                layout = layouts[layer_idx]
                position_tensor = (cache_kwargs or {}).get("cache_position")
                if position_tensor is None or position_tensor.ndim != 1:
                    raise ValueError("Missing one-dimensional actual cache positions")
                positions = tuple(int(item) for item in position_tensor.detach().cpu().tolist())
                forwarded = context[2]
                if positions != forwarded or len(positions) != key_states.shape[2]:
                    raise ValueError("Decoder/cache forwarded positions disagree")
                if before == 0:
                    destinations = tuple(range(layout.length))
                    branch = "initialize"
                    if positions != destinations:
                        raise ValueError("Initial physical slots do not match forwarded positions")
                elif key_states.shape[2] == 1 and layout.length == before + 1:
                    destinations = (before,)
                    branch = "append"
                elif key_states.shape[2] != 1 and layout.length == before:
                    destinations = positions
                    branch = "overwrite"
                else:
                    raise ValueError("Unsupported actual cache update branch")
                frames = ({} if branch == "append" else {
                    position: observer.frames[position] for position in destinations
                    if position in observer.frames
                })
                observer.ledger.observe_decoder_write(
                    layer_idx, destinations, layout, frames=frames,
                )
                observer._remember(cache)
                observer.events.append({
                    "kind": "decoder_write", "layer": layer_idx, "branch": branch,
                    "forwarded_positions": list(positions), "destinations": list(destinations),
                    "position_ids": context[3], "before_length": before,
                    "after_length": layout.length,
                })
            except (ValueError, TypeError, AttributeError, IndexError) as error:
                observer._unknown(cache, f"unsupported write: {error}")
            return result

        @functools.wraps(originals["crop"])
        def crop(cache, *args, **kwargs):
            associated = observer._aliases(cache) if observer.active else False
            result = originals["crop"](cache, *args, **kwargs)
            if observer.active:
                try:
                    if not associated:
                        observer._unknown(cache, "crop received an unassociated cache")
                        return result
                    observer.ledger.observe_crop([item.length for item in cache_layouts(cache)])
                    observer._remember(cache)
                    observer.events.append({"kind": "crop", "lengths": [
                        item.length for item in cache_layouts(cache)
                    ]})
                except (ValueError, TypeError, AttributeError) as error:
                    observer._unknown(cache, f"unsupported crop: {error}")
            return result

        def from_legacy_cache(cls_arg, *args, **kwargs):
            original = originals["from_legacy_cache"].__get__(None, cls_arg)
            observer._reconstruction_depth += 1
            try:
                result = original(*args, **kwargs)
            finally:
                observer._reconstruction_depth -= 1
            if observer.active:
                try:
                    layouts = cache_layouts(result)
                    verified = observer._aliases(result)
                    observer.ledger.observe_reconstruction(layouts, verified_alias=verified)
                    observer._remember(result)
                    observer.events.append({"kind": "reconstruction", "verified_alias": verified,
                                            "layers": len(layouts)})
                except (ValueError, TypeError, AttributeError) as error:
                    observer._unknown(result, f"unsupported reconstruction: {error}")
            return result

        for name, replacement in (("update", update), ("crop", crop),
                                  ("from_legacy_cache", from_legacy_cache)):
            replacement._georeuse_slot_observer = True
            installed = classmethod(replacement) if name == "from_legacy_cache" else replacement
            setattr(cls, name, installed)
            self._restore.append((cls, name, originals[name], installed, True))
        for name in ("reorder_cache", "batch_repeat_interleave", "batch_select_indices"):
            if not hasattr(cls, name):
                continue
            original = getattr(cls, name)
            existed = name in vars(cls)

            def make_unsupported(original, name):
                @functools.wraps(original)
                def unsupported(cache, *args, **kwargs):
                    result = original(cache, *args, **kwargs)
                    if observer.active:
                        observer._unknown(cache, f"unproven cache reindex: {name}")
                    return result
                return unsupported

            installed = make_unsupported(original, name)
            setattr(cls, name, installed)
            self._restore.append((cls, name, original, installed, existed))
        for layer_idx, (decoder, existed, original, signature) in enumerate(forwards):

            def make_forward(original, signature, layer_idx):
                @functools.wraps(original)
                def forward(*args, **kwargs):
                    if not observer.active:
                        return original(*args, **kwargs)
                    bound = signature.bind(*args, **kwargs).arguments
                    cache = bound.get("past_key_value")
                    positions = bound.get("cache_position")
                    position_ids = bound.get("position_ids")
                    actual = (tuple(int(item) for item in positions.detach().cpu().tolist())
                              if positions is not None and positions.ndim == 1 else ())
                    ids = (position_ids.detach().cpu().tolist()
                           if position_ids is not None else None)
                    observer._decoder_stack.append((layer_idx, cache, actual, ids))
                    try:
                        return original(*args, **kwargs)
                    finally:
                        observer._decoder_stack.pop()
                return forward

            installed = make_forward(original, signature, layer_idx)
            decoder.forward = installed
            self._restore.append((decoder, "forward", original, installed, existed))
        self._installed = True
        return self

    def uninstall(self):
        if self.active:
            raise ValueError("Cannot uninstall during active query")
        for owner, name, _original, installed, _existed in reversed(self._restore):
            if vars(owner).get(name) is not installed:
                raise ValueError("Hook ownership changed; refusing to overwrite another hook")
        for owner, name, original, _installed, existed in reversed(self._restore):
            if existed:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self._restore = []
        self._installed = False

    @contextmanager
    def installed(self):
        self.install()
        try:
            yield self
        finally:
            self.uninstall()
