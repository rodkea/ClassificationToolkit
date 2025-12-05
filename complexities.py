import numpy as np

# --- JENSEN SHANNON --- #
def Q0_JensenShannon(k: int) -> float:
  k = float(k)
  if k <= 0:
    raise ValueError("k debe ser positivo") 
  denom = ((k + 1) / k) * np.log(k + 1) - 2.0 * np.log(2.0 * k) + np.log(k)
  if denom == 0:
    raise ZeroDivisionError("Denominador cero para k = {}".format(k))
  return -2 / denom

def JensenShannonDivergence():
  pass

def JensenShannonComplexity():
  pass

# --- JENSEN RENYI --- #

def Q0_JensenRenyi(k: int, q: int) -> float:
  k = float(k)
  q = float(q)
  
  if k <= 0:
      raise ValueError("k debe ser positivo")
  
  num1 = (k + 1)**(1 - q) + (k - 1)
  den1 = (2**(1 - q)) * k
  term1 = np.log(num1 / den1)
  
  term2 = (1 - q) * np.log((k + 1) / (2 * k))
  
  den = term1 + term2
  
  if den == 0:
      raise ZeroDivisionError("La expresión interna dio cero, no se puede invertir.")
  
  return 2 * (q - 1) * (1 / den)


# -- JENSEN TSALLIS --- #
def Q0_JensenTsallis(k: int, q: int) -> float:
    k = float(k)
    q = float(q)

    if k <= 0:
        raise ValueError("k debe ser positivo")
    
    num = (k**q + 1) * (k + 1)**(1 - q) + (k - 1)

    # Denominador
    den = (2**(2 - q)) * k

    frac = num / den

    inner = 1 - frac

    if inner == 0:
        raise ZeroDivisionError("La expresión interna dio cero, no se puede invertir.")

    return (1 - q) * (1 / inner)
