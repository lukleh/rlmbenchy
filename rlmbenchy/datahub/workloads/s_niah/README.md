# S-NIAH

A synthetic needle-in-a-haystack task in the style of RULER, generated from a
seed. One line of the haystack holds the `<needle_key>=<value>` pair; the model
reads the haystack through a tool.

Every load gives one task. The options `seed`, `haystack_lines` and `needle_key`
shape it and are part of its id, so runs are comparable only when all three
match.
