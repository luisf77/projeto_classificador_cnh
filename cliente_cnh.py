import requests

# Escolha o endereço: local ou o link do Render
url = "http://127.0.0.1:8000/classificar"
# url = "https://seu-app-no-render.onrender.com/classificar"

caminho_imagem = (
    input("Digite o caminho da imagem da CNH para enviar à API: ")
    .strip()
    .strip('"')
)

print("\nEscolha o modo de classificação:")
print("  1 - imagem (EfficientNetB0 / Deep Learning)")
print("  2 - features_classicas (73 features -> 65 selecionadas / .pkl)")
print("  3 - ambos (roda os dois na mesma imagem)")

escolha = input("Digite 1, 2 ou 3 [padrão 3]: ").strip()
mapa_modos = {
    "1": "imagem",
    "2": "features_classicas",
    "3": "ambos",
    "": "ambos",
}
modo = mapa_modos.get(escolha, escolha.lower())


def exibir_bloco(titulo: str, dados: dict) -> None:
    print(f"\n📌 {titulo} ({dados.get('arquitetura', 'Modelo')}):")
    print(f"   • Tipo de CNH: {dados.get('tipo_cnh')}")
    print(f"   • Confiança: {dados.get('confianca_percentual')}%")
    print(f"   • Detalhes: {dados.get('probabilidades_detalhadas')}")


try:
    with open(caminho_imagem, "rb") as f:
        files = {"imagem": f}
        data = {"modo": modo}
        print(f"\nEnviando requisição para a API no modo '{modo}'...")
        resposta = requests.post(url, data=data, files=files)

    print(f"Status Code: {resposta.status_code}")

    if resposta.status_code == 200:
        payload = resposta.json()
        modo_retornado = payload.get("modo")

        print(f"\n🎯 RESPOSTA DA API (modo: {modo_retornado}):")
        if modo_retornado == "ambos":
            exibir_bloco("Deep Learning", payload["resultado_imagem"])
            exibir_bloco("Features Clássicas", payload["resultado_features_classicas"])
        else:
            exibir_bloco("Resultado", payload["resultado"])
    else:
        print(f"Erro: {resposta.text}")

except FileNotFoundError:
    print(f"❌ Arquivo não encontrado em: {caminho_imagem}")
except Exception as e:
    print(f"Falha ao conectar com a API: {e}")