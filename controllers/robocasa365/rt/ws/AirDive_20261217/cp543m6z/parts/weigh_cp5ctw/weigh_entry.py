"""Whole WeighIngredients sentence only."""
import weigh
def accepts(text):
    t=weigh.parse(text);return t is not None and'cabinet'in text.casefold()
def run(text,first,send,grab,budget,judge=None):return weigh.run(text,first,send,grab,budget,judge)
