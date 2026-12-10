"""Testes do agente e do PPO; precisam de torch. Motor original permanece intacto."""
import numpy as np
import pytest
import torch
from agent import Agent, PolicyNet, ARCHITECTURE
from train import calculate_gae, ppo_update, parse_args
from tools.matches import valid_action


def test_gae_terminal_nao_usa_valor_seguinte():
    a, r = calculate_gae([1.0], [0.5], [999.0], [1.0], [1.0], 0.9, 0.95)
    np.testing.assert_allclose(a, [0.5])
    np.testing.assert_allclose(r, [1.0])


def test_gae_corte_rollout_faz_bootstrap():
    a, r = calculate_gae([1.0], [0.5], [2.0], [0.0], [0.0], 0.9, 0.95)
    np.testing.assert_allclose(a, [2.3])
    np.testing.assert_allclose(r, [2.8])


def test_gae_nao_vaza_entre_episodios():
    a, _ = calculate_gae([1., 100.], [0., 0.], [0., 0.], [1., 1.], [1., 1.], .9, .95)
    np.testing.assert_allclose(a, [1., 100.])


def test_gae_truncamento_bootstrap_sem_vazar():
    a, _ = calculate_gae([1., 100.], [.5, 0.], [2., 0.], [0., 1.], [1., 1.], .9, .95)
    np.testing.assert_allclose(a, [2.3, 100.])


def test_gae_propagacao_temporal():
    a, _ = calculate_gae([0., 1.], [0., 0.], [0., 0.], [0., 1.], [0., 1.], .9, .5)
    np.testing.assert_allclose(a, [.45, 1.])


def test_contrato_seed_e_pesos(tmp_path):
    torch.manual_seed(17)
    net = PolicyNet()
    p = tmp_path / 'outro_nome.pt'
    torch.save({'model': net.state_dict(), 'architecture': ARCHITECTURE}, p)
    agent = Agent(str(p))
    obs = np.zeros((41,15,15), np.float32)
    agent.reset(5)
    expected = [agent.act(obs) for _ in range(25)]
    agent.reset(5)
    assert expected == [agent.act(obs) for _ in range(25)]
    assert all(type(a) is int and 0 <= a <= 80 for a in expected)
    torch.testing.assert_close(agent.net.actor.weight, net.actor.weight)


def test_pesos_de_outra_arquitetura_falham(tmp_path):
    p = tmp_path / 'old.pt'
    torch.save({'model': {}, 'algorithm': 'reinforce'}, p)
    with pytest.raises(ValueError, match='incompatíveis'): Agent(str(p))


def test_ppo_muda_parametros_com_gradientes_finitos():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    net = PolicyNet()
    args = parse_args(['--epochs','2','--batch-size','4'])
    observations = np.random.default_rng(3).normal(size=(8,41,15,15)).astype(np.float32)
    with torch.no_grad():
        logits, _ = net.actor_critic(torch.from_numpy(observations))
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        old_logs = dist.log_prob(actions)
    old = net.actor.weight.detach().clone()
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    ppo_update(net, optimizer, list(observations), actions.tolist(), old_logs.tolist(),
               np.arange(8,dtype=np.float32), np.ones(8,np.float32), args, torch.device('cpu'))
    assert not torch.equal(old, net.actor.weight)
    assert all(torch.isfinite(p).all() for p in net.parameters())


@pytest.mark.parametrize('a', [True, np.bool_(False), 1.5, -1, 81])
def test_rejeita_acoes_invalidas(a):
    with pytest.raises((TypeError,ValueError)): valid_action(a)
