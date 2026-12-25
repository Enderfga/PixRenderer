# Prompts and first frames

## Prompts

Write one paragraph of plain English that describes the finished video, not the structure video.

1. Start with the picture as a whole: the kind of image, the place and the main subject.
2. Then the look: light, weather, materials, colours, clothes.
3. Then what happens, in order, and how the camera moves.

> A restored classic camper van, cream above and turquoise below, with a chrome bumper, round red tail lights and two
> surfboards on the roof rack, drives along a winding coast road. On the left, behind a white railing, a wide clean
> beach of smooth pale golden sand with blue parasols runs beside the road all the way, then the turquoise sea with
> sailing boats. On the right, palm trees, round green bushes along a low white wall and a green hillside.
> Photorealistic, brilliant clear summer morning, deep blue sky with small white clouds, light grey asphalt. The
> camera follows the van from behind.

- Do not mention the structure video ("a grey box of ...", "following the depth map ...").
- Say what the shapes are. Two boxes on a road can be cars, boats or tanks, and the prompt is what tells them apart.
- Prompts are cut at 512 tokens. About 380 English words fit.

## First frames

A first frame gives the most control over the look, and it stays in the video as frame 0.

1. Take frame 0 of the structure video.
2. Give it to an image model that edits images, and ask for the finished look with "keep the layout, the camera and the
   outline of every object exactly".
3. Check that the result lines up with the structure. Shapes that moved will jump in the first second.

If you only have a picture of the character or the style, pass it as `--reference-image` instead.
