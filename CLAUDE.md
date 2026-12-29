# Trigger word: "check"

When my message is just "check", do this:

1. Read model.py and find what's new or changed since checks.py was last updated.
2. Update checks.py so every class and function in model.py has checks. Create the file if it doesn't exist, and move the checks from the bottom of model.py into it the first time.
3. Add and check the comments and shapes in model.py (see "Comments and shapes" below).
4. Run checks.py with the Python in .venv and show me the full output.
5. End with one line per piece: PASS or FAIL.

## What good checks look like here

- Shapes at full size: 5 strings, 16 bits, width 64, 4 heads, 128 neurons, 8 remembered inputs. Never use sizes of 1 for a shape check, because they hide wrong dimensions.
- Also run everything that touches the bits with 4 bits and 8 bits, not only 16.
- Known numbers: a tiny example with the answer worked out by hand, compared with what the code gives.
- Behaviour: check the piece does its job, not just that it runs. Examples: attention weights add up to 1 for every head; shuffling the bits shuffles the weights; changing one neuron's history changes only that neuron's output.
- For update_history: the list 3, 1, 4, 1, 5, 9, 2, 6 with new input 7 must become 1, 4, 1, 5, 9, 2, 6, 7. With a (5, 128, 8) history and a (5, 128) input it must return (5, 128, 8).
- Fixed random seed. Print a short label with every result.

## Comments and shapes

- Every class and function in model.py gets the same comment style: one or two plain sentences at the top saying what it takes in, what it gives out and what its job is; a short numbered comment for each step saying what it does and why; and the shape at the end of each line.
- Add the comments that are missing, and fix any that no longer match the code.
- Check the shape comments against the real shapes by running the code at full size. Don't trust them by reading alone.
- If the code is wrong, don't write a comment that hides it. Write the shape the line should give, starting with "should be", and report the problem as a failed check.
- Change only comments and the descriptions at the top. Confirm afterwards that the code itself is identical.

## Rules

- I write model.py myself to learn. Never edit its code, apart from moving the old checks out that first time. Comments and the descriptions at the top are the only things you may add or change.
- If a check fails, tell me which piece, what was expected, what came out, and the line to look at. Explain the problem in words. Don't write the fixed code unless I ask.
- Never loosen or delete a check to make it pass. If you think a check is wrong, say so and ask me.
- Don't add new pieces to the model or suggest what to build next.
- Keep checks.py simple: plain functions and prints, no test framework.
