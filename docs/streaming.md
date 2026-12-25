# Streaming

PixRenderer renders a video in blocks. The first block takes 9 structure frames and every later one takes 12, so always
send `stream.next_frames` of them. Only the last block of a video may be 4 or 8 frames shorter, and it ends the stream.
The frames of a block are finished before the next block starts.

```python
from pixrenderer import PixRenderer

renderer = PixRenderer.from_pretrained()
stream = renderer.stream(prompt="...", first_frame=image, strength=1.0, seed=0)
while running:
    structure = engine.capture(stream.next_frames)   # uint8 [N, 704, 1280, 3], numpy or torch
    frames = stream.render(structure)                # uint8 [N, 704, 1280, 3] on the GPU
    show(frames)
    stream.save()
```

## What happens in a block

1. The **structure encoder** turns the new structure frames into latents. It keeps a small cache, so the frames of
   earlier blocks are never encoded again.
2. The transformer reads the structure latents **once** and keeps their keys and values.
3. The video tokens are **denoised in four steps**. They read the reference, the structure and the finished blocks.
4. The **readout** (the feature-coupled streaming decoder of the paper) turns the hidden states of the last step into frames.
5. `save` writes the finished block to memory for the blocks after it. `render` does this by itself when the next block
   starts. Calling it while the frames are on screen makes the next block respond sooner.

## Memory

A stream remembers the reference image, its first block and the last nine latent frames (36 video frames). The memory
is allocated once and does not grow, so a stream can run for as long as you like.

## The fast preset

`renderer.stream(..., fast=True)`, or `--fast` on the command line, takes three steps instead of four in every block
after the first and remembers four recent latent frames instead of nine. It is the schedule of the deployment setting in
the paper. The frame rate reported there also takes two GPUs and 8-bit weights, which this release does not include yet.

## Changing things on the way

One stream has one look and one strength. To change them, open a new stream that starts from the last frame:

```python
last, seen = frames[-1].cpu(), structure[-1:]            # the last frame, and the structure it was made from
del stream                                               # a stream holds about 11 GB, and 24 GB have room for one
stream = renderer.stream(prompt="...", first_frame=last)
structure = np.concatenate([seen, engine.capture(8)])    # 9 frames that begin with the one we already have
frames = stream.render(structure)[1:]                    # the first one repeats the last frame
```

A new prompt takes a few seconds to encode, and the renderer remembers the last one it encoded.
