# Tesla Model 3/Y (pre-2021) console insert: re-divided

Remix of **"Tesla Model 3 & Y Console storage bin (Pre 2021)" by jknutter** (MakerWorld),
itself a remix of [Printables model 430572](https://www.printables.com/model/430572-another-storage-compartment-for-the-center-console).
Licensed **CC BY-NC-SA 4.0**, the same as the original.

The exterior is unchanged. Inside, the front row holds a Warby Parker frame, a Ray-Ban frame,
a Logitech Pebble mouse and a floss dispenser. The back half is a pocket for a lift-out trash bin.

The space under the raised mouse and floss shelves is hollow. An original little tree guardian
stands in it, holding both shelves up. Lift the trash bin out to see it through the arched windows
in the pocket wall (you can also peek through the diamond vents in the front wall).
It is printed as part of the insert, without supports: every overhang on it is 45° or steeper.

- `console_insert.3mf`: the insert, with the guardian (print upright, as saved)
- `console_trash_bin.3mf`: the trash bin (print upright; a brim is recommended)
- `make_console_insert.py ORIGINAL.3mf`: rebuilds both from the original model file
  (needs numpy, scipy, scikit-image and manifold3d)
- `tree_guardian.py`: builds the guardian figure (used by the script above)
- `preview_guardian_window.png`, `preview_guardian_cutaway.png`: renders of the guardian
