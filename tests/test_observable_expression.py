"""Check that simplified input preserves insertion, sampling and Wilson semantics."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'workflow'))
from observable_expression import infer_observable_expression, ExpressionInputError
from observable_specification import validate_observable_specification, resolve_observable_sampling, expand_observable_samples
from pipeline_ui import build_user_config, config_to_ui_defaults, UIInputError
from pipeline_runtime import validate_config

EXPRESSION = r'\bar{\psi}(zn) W(zn,0) \gamma^- \psi(0), n^\mu = (1,1), \gamma^- = \gamma^0 - \gamma^1'


def config(expression=EXPRESSION, grid=None, **kwargs):
    return build_user_config(model='Schwinger model',parameter_rows=[{'name':'L','value':'5'}],
        expression=expression,operator_rows=[],grid_rows=grid if grid is not None else [{'variable':'z','values':'-2:2'}],
        transporter_rows=[],ordering='as_written',components=['real','imag'],constraints='',maximum_points=10000,
        bra={'kind':'sector_eigenstate','level_index':1,'quantum_numbers':{'charge':0}},ket='Vacuum',llm='gpt-6-sol',expression_driven=True,**kwargs)


class ExpressionInputTests(unittest.TestCase):
    def test_light_ray_coordinates_and_wilson_orientation(self):
        result=infer_observable_expression(EXPRESSION)
        self.assertEqual(result['variables'],['z'])
        self.assertEqual(result['operators'][0]['position'],{'t_index':'z','x_index':'z'})
        self.assertEqual(result['operators'][1]['position'],0)
        link=result['transporters'][0]
        self.assertEqual((link['from'],link['to']),('operator_2','operator_1'))
        self.assertIn('step ordering',link['path'])

    def test_keep_gamma_definition_in_authoritative_expression(self):
        cfg=config()
        self.assertEqual(cfg['observable']['expression'],EXPRESSION)
        self.assertEqual(cfg['observable']['input_mode'],'expression')
        normalized=validate_config(cfg,str(Path('workflow').resolve()))
        self.assertIn('observable',normalized.get('agent1',normalized))

    def test_n_point_repeated_operators_and_origin(self):
        result=infer_observable_expression(r'\langle\phi|O(x_{1})O(x_2)O(x_1)O(0)|\psi\rangle')
        self.assertEqual(result['variables'],['x_1','x_2'])
        self.assertEqual(len(result['operators']),4)
        self.assertEqual(result['operators'][-1]['position'],0)

    def test_fixed_positions_need_no_grid(self):
        self.assertEqual(infer_observable_expression('O(0)O(-2)')['variables'],[])
        self.assertEqual(config('O(0)',[])['observable']['position_grid'],{})

    def test_hamiltonian_is_global(self):
        self.assertEqual(config('H',[])['observable']['operators'][0]['position'],'global')

    def test_direction_with_zero_and_negative_components(self):
        result=infer_observable_expression(r'O(zn)O(0), n^\mu=(1,0,-1)')
        self.assertEqual(result['operators'][0]['position'],{'t_index':'z','x_index':0,'y_index':'-1*(z)'})

    def test_plain_mu_legacy_default(self):
        result=infer_observable_expression(r'\bar{\psi}(z n)W(z n,0)\psi(0), n^mu=(1,1)')
        self.assertEqual(result['variables'],['z'])

    def test_vector_valued_grid(self):
        cfg=config('O(x_1)O(0)',[{'variable':'x_1','values':'[[0,0],[1,2]]'}])
        spec=validate_observable_specification(cfg['observable'])
        resolved=resolve_observable_sampling(spec,{'L':5})
        self.assertEqual([p['values']['x_1'] for p in expand_observable_samples(resolved)],[[0,0],[1,2]])

    def test_scalar_range_is_resolved(self):
        spec=validate_observable_specification(config()['observable'])
        resolved=resolve_observable_sampling(spec,{'L':5})
        self.assertEqual([p['values']['z'] for p in expand_observable_samples(resolved)],[-2,-1,0,1,2])

    def test_ambiguous_or_missing_endpoint_is_rejected(self):
        for expr in ['O(z)O(z)W(z,0)O(0)','O(z)W(z,0)','O(z)W(z,0,1)O(0)']:
            with self.subTest(expr=expr),self.assertRaises(ExpressionInputError):
                infer_observable_expression(expr)

    def test_unsupported_expression_needs_explicit_editor(self):
        for expr in [r'\int O(x) dx',r'O(f(x))','O(x[0])','something without insertions','O(x',r'O(z)W^\dagger(z,0)O(0)']:
            with self.subTest(expr=expr),self.assertRaises(ExpressionInputError):
                infer_observable_expression(expr)

    def test_missing_or_extra_grid_cannot_launch(self):
        for grid in [[],[{'variable':'wrong','values':'0,1'}]]:
            with self.assertRaises(UIInputError):config(grid=grid)

    def test_reload_expression_mode_and_manual_mode(self):
        cfg=config()
        self.assertFalse(config_to_ui_defaults(cfg)['manual_observable'])
        cfg['observable']['input_mode']='manual'
        self.assertTrue(config_to_ui_defaults(cfg)['manual_observable'])

if __name__=='__main__':unittest.main()
