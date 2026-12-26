"""Select exactly one local desktop policy. Do not fall back when authentication fails."""
from transport import RtcConfig
from transport.trusted import TrustedServer, ServerPin
from transport.signaling import CATALOG_PROTOCOLS, SINGLE_PROTOCOLS, ExternalListener
from .addresses import desktop_network


def external_options(config, network):
    rtc = RtcConfig(**({"media_reports": True} | config["rtc"]))
    return dict(host=network["host"], port=network["port"], tls=None, config=rtc)


def external_listener(config):
    return ExternalListener(), external_options(config, desktop_network(config["network"]))


def trusted_listener(config):
    network = desktop_network(config["network"])
    protocols = CATALOG_PROTOCOLS if config.get("models") else SINGLE_PROTOCOLS
    policy = TrustedServer(config["_trusted"][None], network, protocols)
    options = dict(host=policy.host, port=network["port"], tls=policy.context, gate=policy,
                   config=RtcConfig(**({"media_reports": True} | config["rtc"])))
    return policy, options


def trusted_channel(config, network, route):
    return dict(host=network["host"], port=network["port"],
                tls=ServerPin(config["_trusted"][route], CATALOG_PROTOCOLS),
                config=RtcConfig(**({"media_reports": True} | config["rtc"])),
                pin_preflight=True, server_hostname=network.get("server_name") or network["host"])
