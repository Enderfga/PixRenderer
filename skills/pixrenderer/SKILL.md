---
name: pixrenderer
description: Turn a structure video (grey box, semantic map, depth, skeletons, body mesh, stick figure, line drawing) into finished video with PixRenderer. Writes the prompt, makes and checks a first frame, renders, and looks at the result. Use when a user has a rough animation, an engine capture or a blockout and wants it to look finished, or when a PixRenderer render came out wrong.
---

# Rendering with PixRenderer

The structure video gives the layout, the camera and the motion. The prompt and one image give the look. Most bad renders
come from a prompt that does not say what the shapes are, or from a first frame that does not line up.

## 1. Look at the structure

```bash
ffmpeg -i structure.mp4 -vf "select='not(mod(n,24))',scale=640:-1,tile=4x2" -frames:v 1 sheet.jpg
```

Name every shape before you write: which box is a car, which one is a bus, who walks where, what the camera does. Ask the
user if a shape could be two things.

## 2. Write the prompt

One paragraph of plain English about the **finished** video, 80 to 300 words:

1. the kind of image, the place and the main subject,
2. light, weather, materials, colours, clothes,
3. what happens, in order, and how the camera moves.

- Never mention the structure video, grey boxes, maps or proxies.
- Give every shape from step 1 a name and a look.
- Say the camera motion that is in the video, not one you would like.

## 3. Make a first frame

It decides the look more than anything else. Save frame 0 and give it to an image model that edits images:

```bash
ffmpeg -i structure.mp4 -frames:v 1 frame0.png
```

> Finish this frame as [the look]. Keep the layout, the camera and the outline of every object exactly where they are. Do
> not add, move or remove anything.

For a **stand-in** (a figure of blocks, spheres or sticks), draw the character in the pose of the stand-in with its own
body. The video takes the motion of the stand-in and the build of the character.

Check that it lines up. Edges of the two pictures have to fall on each other:

```bash
ffmpeg -i frame0.png -i first.png -filter_complex "[1:v][0:v]scale2ref[a][b];[a][b]blend=all_mode=average" -frames:v 1 check.jpg
```

If something moved, make the image again. A shape in the wrong place jumps in the first second. If you only have a picture
of the character or the style, use it as `--reference-image`, and the first frame is made by the model.

## 4. Render

```bash
python scripts/render.py --structure structure.mp4 --first-frame first.png --prompt prompt.txt --out render.mp4 --side-by-side
```

Render the first five seconds before a long video (`--max-frames 121`). `--variant offline` follows the prompt and the structure
more closely on a short clip.
When the look is right, `--upscale` also writes the video at 3840×2112.

## 5. Look at the result

| What you see | What to change |
|---|---|
| An object turned into something else | name it in the prompt, with its place in the picture |
| The look drifts away from the first frame | describe the same look in the prompt. The two must agree |
| Blocky outlines of the draft | `--strength 0.6` |
| Colours of the draft show through | say the wanted colours in the prompt, and draw the draft in grey |
| A jump right after the start | the first frame does not line up, see step 3 |
| One bad moment in a good clip | another `--seed` |

Look at frames from the beginning, the middle and the end before you call it done.
