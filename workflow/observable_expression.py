"""Conservative local extraction of positioned operators and Wilson endpoints.

The original expression remains authoritative. Unsupported notation requires the
explicit editor rather than guessing a physical definition or spending an LLM call.
"""
from __future__ import annotations
import ast
import re


class ExpressionInputError(ValueError):
    pass


# Decorations are retained as part of the operator, including bar/hat/subscripts.
_ATOM = r'(?:\\(?:bar|overline|hat|tilde|mathcal|mathrm|operatorname)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\\[A-Za-z]+|[A-Za-z][A-Za-z0-9]*)'
_LABEL = re.compile(_ATOM + r'(?:\s*[_^]\s*(?:\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z0-9+-]))*\s*\(')
_AXIS = ('t_index', 'x_index', 'y_index', 'z_index')


def _symbol(text):
    return re.sub(r'_\{([A-Za-z0-9]+)\}', r'_\1', text.strip())


def _argument(text):
    """Normalize scalar coordinate algebra, never evaluate user code."""
    text = _symbol(text).replace(' ', '')
    try:
        node = ast.parse(text, mode='eval')
    except SyntaxError as error:
        raise ExpressionInputError('Unsupported coordinate notation; use the advanced operator editor.') from error
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
               ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Constant)
    if any(not isinstance(n, allowed) for n in ast.walk(node)):
        raise ExpressionInputError('Coordinates must be symbols, numbers, or sums/products of them.')
    if any(isinstance(n, ast.Constant) and (isinstance(n.value, bool) or not isinstance(n.value, (int,float))) for n in ast.walk(node)):
        raise ExpressionInputError('Coordinate constants must be numeric.')
    variables = list(dict.fromkeys(n.id for n in ast.walk(node) if isinstance(n, ast.Name)))
    if isinstance(node.body, ast.Constant):
        return node.body.value, variables
    if isinstance(node.body, ast.UnaryOp) and isinstance(node.body.operand, ast.Constant):
        value = node.body.operand.value
        return (-value if isinstance(node.body.op, ast.USub) else value), variables
    return text, variables


def infer_observable_expression(expression):
    text = expression.replace(r'\left', '').replace(r'\right', '').replace(r'\,', ' ')
    directions = {}
    for match in re.finditer(r'\b([A-Za-z])(?:\^\{?(?:\\mu|mu)\}?)?\s*=\s*\(([-+\d.,\s]+)\)', text):
        try:
            values = [float(x.strip()) for x in match[2].split(',')]
        except ValueError:
            continue
        if 1 <= len(values) <= 4:
            directions[match[1]] = [int(x) if x.is_integer() else x for x in values]
    # Definitions after the observable are not additional insertions.
    body = re.split(r',\s*(?:[A-Za-z](?:\^\{?(?:\\mu|mu)\}?)?|\\gamma\s*\^\s*(?:\{[+-]\}|[+-]))\s*=', text, maxsplit=1)[0]
    operators, links, variables = [], [], []
    cursor = 0
    while match := _LABEL.search(body, cursor):
        opening = match.end()-1
        level, end = 1, opening+1
        while end < len(body) and level:
            level += (body[end]=='(') - (body[end]==')')
            end += 1
        if level:
            raise ExpressionInputError('Unbalanced coordinate parentheses.')
        label = body[match.start():opening].strip()
        argument = body[opening+1:end-1].strip()
        cursor = end
        if label == 'W':
            endpoints = [x.strip() for x in argument.split(',')]
            if len(endpoints)!=2:
                raise ExpressionInputError('Write a Wilson line as W(target, source), or use the advanced editor.')
            links.append(endpoints)
            continue
        if re.match(r'W[_^]', label):
            raise ExpressionInputError('Decorated Wilson lines require the advanced editor to preserve path and orientation.')
        if label in ('exp','sin','cos',r'\exp',r'\sin',r'\cos'):
            raise ExpressionInputError('Composite functions require the advanced operator editor.')
        if any(mark in body[:match.start()] for mark in (r'\int', r'\sum')):
            raise ExpressionInputError('Integrated or summed insertion coordinates require the advanced editor.')
        position, names = _position(argument, directions)
        for name in names:
            if name not in variables:
                variables.append(name)
        operators.append({'id':f'operator_{len(operators)+1}', 'operator':label, 'position':position,
                          '_argument':re.sub(r'\s+', '', _symbol(argument))})
    if not operators:
        if body.strip() in ('H','Hamiltonian','Hamiltonian: H'):
            operators = [{'id':'operator_1','operator':'H','position':'global','_argument':'global'}]
        else:
            raise ExpressionInputError('No positioned operators detected. Write O(x), or use the advanced operator editor.')
    transporters=[]
    for target, source in links:
        endpoints=[]
        for arg in (source,target):
            key=re.sub(r'\s+', '', _symbol(arg))
            candidates=[o['id'] for o in operators if o['_argument']==key]
            if len(candidates)!=1:
                raise ExpressionInputError('Wilson endpoints are ambiguous. Use the advanced editor to select the intended insertions.')
            endpoints.append(candidates[0])
        transporters.append({'id':f'W_{len(transporters)+1}', 'from':endpoints[0], 'to':endpoints[1],
            'path':'Straight segment from source to target in continuum spacetime. Discretize using an ordered nearest-neighbor staircase approximating that segment; Agent2 must specify the step ordering and orientation explicitly and use it consistently in all implementations.'})
    for op in operators:
        op.pop('_argument')
    return {'operators':operators, 'variables':variables, 'transporters':transporters}


def _position(argument, directions):
    argument = _symbol(argument).replace(' ', '')
    for direction, values in directions.items():
        if argument.endswith(direction) and argument != direction:
            scalar=argument[:-len(direction)].rstrip('*')
            value,names=_argument(scalar)
            return {axis:0 if factor==0 else value if factor==1 else f'{factor}*({value})'
                    for axis,factor in zip(_AXIS,values)}, names
    parts=argument.split(',')
    if len(parts)>1:
        if len(parts)>len(_AXIS):
            raise ExpressionInputError('Use the advanced editor for coordinates with more than four components.')
        values=[_argument(part) for part in parts]
        return dict(zip(_AXIS,[v for v,_ in values])), list(dict.fromkeys(n for _,ns in values for n in ns))
    return _argument(argument)
